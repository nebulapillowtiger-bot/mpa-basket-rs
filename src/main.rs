//! Command line interface for `mpa-basket`.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use clap::{Parser, Subcommand};
use num_bigint::BigUint;
use num_traits::Zero;

use mpa_basket::basket::{
    compute_criticality, count_optimal_paths, coverage, relative_criticality_fractions,
    select_basket_with, TieRule,
};
use mpa_basket::dag::Dag;
use mpa_basket::paths::{
    degree_stats, greedy_degree_path, key_route_main_path, local_backward_main_path,
    local_main_path, path_weight, random_path, shortest_path_unit, DegreeKind, DegreeRule, Rng,
    SearchStrategy,
};
use mpa_basket::prepare;
use mpa_basket::stats::{degree_distribution, network_stats, overflow_risk};
use mpa_basket::weights::{build_weights, render_weight, Weighting};

#[derive(Parser, Debug)]
#[command(
    name = "mpa-basket",
    version,
    about = "Generalised criticality and basket extraction for DAGs (main path analysis)",
    long_about = "Implements the methods of 'Understanding Main Path Analysis' \
                  (Price & Evans, arXiv:2512.12355): traversal-count weights \
                  (SPC/SPLC/SPNP), their entropy forms, generalised criticality, \
                  and baskets of near-critical nodes."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Parser, Debug, Clone)]
struct InputArgs {
    /// Edge list file: one `source target` pair per line (whitespace, comma or
    /// tab delimited). Lines starting with # or % are ignored.
    edge_list: String,

    /// Skip the first line of the file.
    #[arg(long)]
    has_header: bool,

    /// Swap each pair, so `citing cited` files become information-flow order.
    #[arg(long)]
    reverse: bool,

    /// Always add synthetic global source/sink nodes, even if the input already
    /// has exactly one of each.
    #[arg(long)]
    force_interval: bool,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Network summary: nodes, edges, sources, sinks, components, longest path.
    Info {
        #[command(flatten)]
        input: InputArgs,

        /// Also report in/out/total degree distributions.
        #[arg(long)]
        degrees: bool,
    },

    /// Break cycles in a raw edge list and write a clean DAG.
    ///
    /// Section 5 notes that raw citation data carries a few cycles, from
    /// ambiguous publication dates or data errors, which are removed before
    /// analysis. This does that deterministically and reports what it dropped.
    Prepare {
        #[command(flatten)]
        input: InputArgs,

        /// Where to write the acyclic edge list.
        output: String,

        /// Write original labels rather than integer ids.
        #[arg(long)]
        keep_labels: bool,
    },

    /// Compute generalised criticality and emit the basket B^(G)(f).
    Basket {
        #[command(flatten)]
        input: InputArgs,

        /// Edge weighting: unit, spc, spe, splc, splc-entropy, spnp, spnp-entropy.
        #[arg(long, default_value = "unit")]
        weight: Weighting,

        /// Budget f: fraction of nodes to include. 0 selects exactly the
        /// critical nodes (c = 0).
        #[arg(long, default_value_t = 0.0)]
        budget: f64,

        /// Write basket nodes to this CSV instead of stdout.
        #[arg(long)]
        output: Option<String>,

        /// Also write every node's criticality, not just the basket.
        #[arg(long)]
        all_nodes: bool,
    },

    /// Compute main paths and comparison paths, and weigh each under every
    /// weighting (the shape of Table 4).
    Paths {
        #[command(flatten)]
        input: InputArgs,

        /// Weightings to score each path under.
        #[arg(long, value_delimiter = ',', default_value = "unit,spc,spe")]
        weights: Vec<Weighting>,

        /// Seed for the random path.
        #[arg(long, default_value_t = 0)]
        seed: u64,

        /// Follow the lowest-degree successor, the literal reading of eq. (B.2),
        /// instead of the highest degree described in Section 2.3.3.
        #[arg(long)]
        greedy_lowest_degree: bool,

        /// Main path search strategies to compare: global, local,
        /// local-backward, key-route (Appendix A.3). Comma separated.
        #[arg(long, value_delimiter = ',', default_value = "global")]
        search: Vec<SearchStrategy>,

        /// Report how many distinct paths achieve the optimum under each
        /// weighting. Exact for integer weightings; entropy weightings are
        /// compared at their 18-decimal fixed scale.
        #[arg(long)]
        degeneracy: bool,

        /// Write the path node sequences to this directory.
        #[arg(long)]
        output_dir: Option<String>,
    },

    /// Basket coverage phi(P,B) of main paths within baskets (Tables 9 and 10).
    Coverage {
        #[command(flatten)]
        input: InputArgs,

        /// Weightings used to build baskets.
        #[arg(long, value_delimiter = ',', default_value = "unit,spc,spe")]
        basket_weights: Vec<Weighting>,

        /// Weightings whose main paths are measured.
        #[arg(long, value_delimiter = ',', default_value = "unit,spc,spe")]
        path_weights: Vec<Weighting>,

        /// Budgets to report. 0 means critical nodes only.
        #[arg(long, value_delimiter = ',', default_value = "0,0.01,0.05")]
        budgets: Vec<f64>,

        /// Take exactly round(f|V|) nodes instead of including every node tied
        /// at the threshold. Preserves the fixed-size convention used by
        /// earlier drafts; eq. (2.16) as written is the default.
        #[arg(long)]
        exact_rank: bool,
    },
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {}", e);
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();
    match cli.command {
        Command::Info { input, degrees } => cmd_info(&input, degrees),
        Command::Prepare {
            input,
            output,
            keep_labels,
        } => cmd_prepare(&input, &output, keep_labels),
        Command::Basket {
            input,
            weight,
            budget,
            output,
            all_nodes,
        } => cmd_basket(&input, weight, budget, output.as_deref(), all_nodes),
        Command::Paths {
            input,
            weights,
            seed,
            greedy_lowest_degree,
            search,
            degeneracy,
            output_dir,
        } => cmd_paths(
            &input,
            &weights,
            seed,
            greedy_lowest_degree,
            &search,
            degeneracy,
            output_dir.as_deref(),
        ),
        Command::Coverage {
            input,
            basket_weights,
            path_weights,
            budgets,
            exact_rank,
        } => cmd_coverage(&input, &basket_weights, &path_weights, &budgets, exact_rank),
    }
}

fn load(input: &InputArgs) -> Result<(mpa_basket::Loaded, Vec<u32>), String> {
    let t0 = Instant::now();
    let (loaded, topo) = prepare(
        &input.edge_list,
        input.has_header,
        input.reverse,
        input.force_interval,
    )?;
    eprintln!(
        "loaded {} nodes, {} edges in {:.3}s{}",
        loaded.original_nodes,
        loaded.original_edges,
        t0.elapsed().as_secs_f64(),
        if loaded.induced {
            " (induced interval: added global source and sink)"
        } else {
            ""
        }
    );
    Ok((loaded, topo))
}

fn cmd_info(input: &InputArgs, degrees: bool) -> Result<(), String> {
    let (loaded, topo) = load(input)?;
    let dag = &loaded.dag;

    let crit = compute_criticality(
        dag,
        &topo,
        loaded.source,
        loaded.sink,
        &build_weights(dag, &topo, loaded.source, loaded.sink, Weighting::UNIT),
    );

    // Source/sink counts of the original graph, before inducing the interval.
    let (n_src, n_snk) = if loaded.original_nodes == 0 {
        (0, 0)
    } else if loaded.induced {
        (
            dag.out_degree_of(loaded.source),
            dag.in_degree_of(loaded.sink),
        )
    } else {
        (1, 1)
    };

    println!("nodes                {}", loaded.original_nodes);
    println!("edges                {}", loaded.original_edges);
    println!(
        "mean degree          {:.3}",
        2.0 * loaded.original_edges as f64 / loaded.original_nodes.max(1) as f64
    );
    println!("sources              {}", n_src);
    println!("sinks                {}", n_snk);
    println!("induced interval     {}", loaded.induced);
    // An induced interval adds the two synthetic edges s -> source and
    // sink -> t to every source-to-sink path; report the original length.
    let two = BigUint::from(2u32);
    let longest = if !loaded.induced {
        crit.h_max.clone()
    } else if crit.h_max >= two {
        &crit.h_max - &two
    } else {
        // No edges at all: the interval is the single edge s -> t.
        BigUint::zero()
    };
    println!("longest path (unit)  {}", longest);
    let unit_critical = original_criticality(&crit.criticality, &loaded)
        .iter()
        .filter(|c| c.is_zero())
        .count();
    println!(
        "unit-critical nodes  {} ({:.3}%)",
        unit_critical,
        100.0 * unit_critical as f64 / loaded.original_nodes.max(1) as f64
    );

    // Weak components and LWCC, the remaining Table E.1 columns.
    //
    // These must be measured on the ORIGINAL graph, not the induced interval:
    // the synthetic global source and sink join every component to every other,
    // which would always report a single component covering the whole network.
    let (orig_n, orig_edges, orig_labels) =
        mpa_basket::dag::load_edge_list(&input.edge_list, input.has_header, input.reverse)?;
    let orig_dag = mpa_basket::dag::Dag::from_edges(orig_n, &orig_edges, orig_labels);
    let st = network_stats(&orig_dag, loaded.original_nodes, loaded.original_edges);
    println!("weak components      {}", st.weak_components);
    println!("largest component    {}", st.lwcc);
    println!("fraction in LWCC     {:.4}", st.lwcc_fraction);

    if degrees {
        // Also on the original graph: the synthetic source has one edge per
        // source and would otherwise dominate the maximum out-degree.
        let (out_d, in_d, tot) = degree_distribution(&orig_dag);
        println!();
        println!(
            "{:<10} {:>10} {:>10} {:>8} {:>10}",
            "degree", "mean", "median", "max", "sd"
        );
        for (name, d) in [("out", out_d), ("in", in_d), ("total", tot)] {
            println!(
                "{:<10} {:>10.3} {:>10.1} {:>8} {:>10.3}",
                name, d.mean, d.median, d.max, d.std_dev
            );
        }
    }

    // Numerical hazard of Section 2.6.
    let spc = build_weights(
        dag,
        &topo,
        loaded.source,
        loaded.sink,
        "spc".parse().unwrap(),
    );
    let max_count = spc
        .max_count()
        .cloned()
        .unwrap_or_else(num_bigint::BigUint::default);
    println!();
    println!(
        "f64 overflow risk    {}",
        overflow_risk(&max_count).describe()
    );
    Ok(())
}

fn cmd_prepare(input: &InputArgs, output: &str, keep_labels: bool) -> Result<(), String> {
    use mpa_basket::dag::{load_edge_list, remove_cycles};

    let t0 = Instant::now();
    let (n, edges, labels) = load_edge_list(&input.edge_list, input.has_header, input.reverse)?;
    eprintln!("read      {} nodes, {} edges", n, edges.len());

    let result = remove_cycles(n, &edges);
    eprintln!(
        "  dropped {} back-edge(s) to break cycles",
        result.removed.len()
    );

    // An edge list cannot record a node with no edges, so a node whose only
    // edges were self-loops or removed back-edges is absent from the output.
    let mut has_edge = vec![false; n];
    for &(u, v) in &result.edges {
        has_edge[u as usize] = true;
        has_edge[v as usize] = true;
    }
    let kept_nodes = has_edge.iter().filter(|&&b| b).count();
    if kept_nodes < n {
        eprintln!("  dropped {} node(s) left with no edges", n - kept_nodes);
    }
    eprintln!(
        "wrote     {} nodes, {} edges ({:.4}% of edges removed) in {:.3}s",
        kept_nodes,
        result.edges.len(),
        100.0 * result.removed.len() as f64 / edges.len().max(1) as f64,
        t0.elapsed().as_secs_f64()
    );

    let mut f = BufWriter::new(
        File::create(output).map_err(|e| format!("cannot write {}: {}", output, e))?,
    );
    writeln!(
        f,
        "# derived from {} by mpa-basket prepare",
        input.edge_list
    )
    .map_err(|e| format!("write failed: {}", e))?;
    writeln!(
        f,
        "# {} nodes, {} edges; removed {} back-edges",
        kept_nodes,
        result.edges.len(),
        result.removed.len()
    )
    .map_err(|e| format!("write failed: {}", e))?;
    for (u, v) in &result.edges {
        if keep_labels {
            writeln!(f, "{}\t{}", labels[*u as usize], labels[*v as usize])
        } else {
            writeln!(f, "{}\t{}", u, v)
        }
        .map_err(|e| format!("write failed: {}", e))?;
    }
    Ok(())
}

fn cmd_basket(
    input: &InputArgs,
    weight: Weighting,
    budget: f64,
    output: Option<&str>,
    all_nodes: bool,
) -> Result<(), String> {
    let (loaded, topo) = load(input)?;
    let dag = &loaded.dag;

    let t0 = Instant::now();
    let w = build_weights(dag, &topo, loaded.source, loaded.sink, weight);
    let t_weights = t0.elapsed();
    if weight.is_integer_count() {
        eprintln!(
            "largest traversal count has {} decimal digits",
            w.max_digits
        );
    }

    let t1 = Instant::now();
    let crit = compute_criticality(dag, &topo, loaded.source, loaded.sink, &w);
    let t_crit = t1.elapsed();

    let population = loaded.original_nodes;
    let original = original_criticality(&crit.criticality, &loaded);
    let b = select_basket_with(original, budget, population, TieRule::IncludeTies);

    eprintln!(
        "weights {:.3}s, criticality {:.3}s",
        t_weights.as_secs_f64(),
        t_crit.as_secs_f64()
    );

    println!("# weighting          {}", weight.label());
    println!(
        "# H^(G)              {}",
        render_weight(&crit.h_max, weight)
    );
    if loaded.induced {
        println!("# induced interval   H^(G), height and depth include the synthetic end edges");
    }
    println!("# budget f           {}", budget);
    println!(
        "# threshold c_r      {}",
        render_weight(&b.threshold, weight)
    );
    println!(
        "# critical nodes     {}",
        original.iter().filter(|c| c.is_zero()).count()
    );
    println!(
        "# basket size        {} ({:.4}% of {} nodes)",
        b.nodes.len(),
        100.0 * b.nodes.len() as f64 / population.max(1) as f64,
        population
    );

    // Relative-criticality distribution, as tabulated in Table 3.
    let fracs = relative_criticality_fractions(original, &[0.01, 0.05, 0.10, 0.20], population);
    let parts: Vec<String> = fracs
        .iter()
        .map(|(t, _, f)| format!("<={:.2}: {:.1}%", t, 100.0 * f))
        .collect();
    println!("# c/cmax fractions   {}", parts.join("   "));

    let synthetic = |v: usize| loaded.induced && (v == loaded.source || v == loaded.sink);

    let mut sink: Box<dyn Write> = match output {
        Some(p) => Box::new(BufWriter::new(
            File::create(p).map_err(|e| format!("cannot write {}: {}", p, e))?,
        )),
        None => Box::new(BufWriter::new(std::io::stdout())),
    };

    writeln!(sink, "node,criticality,height,depth,in_basket")
        .map_err(|e| format!("write failed: {}", e))?;

    let emit: Vec<u32> = if all_nodes {
        (0..dag.len() as u32).collect()
    } else {
        b.nodes.clone()
    };

    let in_basket: Vec<bool> = {
        let mut m = vec![false; dag.len()];
        for &v in &b.nodes {
            m[v as usize] = true;
        }
        m
    };

    for v in emit {
        let vi = v as usize;
        if synthetic(vi) {
            continue;
        }
        writeln!(
            sink,
            "{},{},{},{},{}",
            dag.labels[vi],
            render_weight(&crit.criticality[vi], weight),
            render_weight(&crit.height[vi], weight),
            render_weight(&crit.depth[vi], weight),
            in_basket[vi]
        )
        .map_err(|e| format!("write failed: {}", e))?;
    }
    sink.flush().map_err(|e| format!("flush failed: {}", e))?;

    if let Some(p) = output {
        eprintln!("wrote {}", p);
    }
    Ok(())
}

/// Criticalities of the original nodes only. The synthetic source and sink of
/// an induced interval are appended after the original nodes and are critical
/// by construction, so counting them would inflate critical-node counts,
/// basket sizes and coverage.
fn original_criticality<'a>(
    criticality: &'a [BigUint],
    loaded: &mpa_basket::Loaded,
) -> &'a [BigUint] {
    &criticality[..loaded.original_nodes.min(criticality.len())]
}

fn strip_synthetic(path: &[usize], loaded: &mpa_basket::Loaded) -> Vec<usize> {
    if !loaded.induced {
        return path.to_vec();
    }
    path.iter()
        .copied()
        .filter(|&v| v != loaded.source && v != loaded.sink)
        .collect()
}

/// Number of edges of a path in the original graph, leaving out the two
/// synthetic end edges of an induced interval.
fn original_edge_count(path: &[usize], loaded: &mpa_basket::Loaded) -> usize {
    strip_synthetic(path, loaded).len().saturating_sub(1)
}

fn cmd_paths(
    input: &InputArgs,
    weights: &[Weighting],
    seed: u64,
    greedy_lowest: bool,
    search: &[SearchStrategy],
    degeneracy: bool,
    output_dir: Option<&str>,
) -> Result<(), String> {
    let (loaded, topo) = load(input)?;
    let dag = &loaded.dag;
    let (s, t) = (loaded.source, loaded.sink);

    // Build every requested weighting once, and reuse.
    let built: Vec<_> = weights
        .iter()
        .map(|&w| {
            let t0 = Instant::now();
            let ew = build_weights(dag, &topo, s, t, w);
            eprintln!(
                "built {} weights in {:.3}s (max {} digits)",
                w.label(),
                t0.elapsed().as_secs_f64(),
                ew.max_digits
            );
            (w, ew)
        })
        .collect();

    // Candidate paths.
    let mut named: Vec<(String, Vec<usize>)> = Vec::new();

    for (w, ew) in &built {
        let crit = compute_criticality(dag, &topo, s, t, ew);
        for &strategy in search {
            let t0 = Instant::now();
            let p = match strategy {
                SearchStrategy::Global => crit.main_path(s, t),
                SearchStrategy::Local => local_main_path(dag, &topo, s, t, ew),
                SearchStrategy::LocalBackward => local_backward_main_path(dag, &topo, s, t, ew),
                SearchStrategy::KeyRoute => key_route_main_path(dag, &topo, s, t, ew),
            };
            eprintln!(
                "{} main path under {} : {} edges in {:.3}s",
                strategy.label(),
                w.label(),
                original_edge_count(&p, &loaded),
                t0.elapsed().as_secs_f64()
            );
            let name = if strategy == SearchStrategy::Global {
                format!("longest[{}]", w.label())
            } else {
                format!("{}[{}]", strategy.label(), w.label())
            };
            named.push((name, p));
        }
        if degeneracy {
            let n_opt = count_optimal_paths(dag, &topo, s, t, ew, &crit);
            let digits = n_opt.to_string();
            let shown = if digits.len() > 24 {
                format!("{}...({} digits)", &digits[..12], digits.len())
            } else {
                digits
            };
            println!("# distinct optimal paths under {:<5} {}", w.label(), shown);
        }
    }

    named.push((
        "shortest[unit]".to_string(),
        shortest_path_unit(dag, &topo, s, t),
    ));
    named.push((
        "greedy[degree]".to_string(),
        greedy_degree_path(
            dag,
            &topo,
            s,
            t,
            if greedy_lowest {
                DegreeRule::Lowest
            } else {
                DegreeRule::Highest
            },
            DegreeKind::Out,
        ),
    ));
    let mut rng = Rng::seed_from_u64(seed);
    named.push((
        "random".to_string(),
        random_path(dag, &topo, s, t, &mut rng),
    ));

    // Report. Paths are found on the interval, so each weight L[...] is the
    // objective that was maximised and includes the two synthetic end edges of
    // an induced interval; edge counts and degrees describe the original graph.
    if loaded.induced {
        println!(
            "# induced interval: L[...] includes the synthetic end edges; edges and degrees do not"
        );
    }
    print!("{:<22} {:>8}", "path", "edges");
    for (w, _) in &built {
        print!(" {:>26}", format!("L[{}]", w.label()));
    }
    println!(" {:>10} {:>10}", "meanDeg", "sdDeg");

    for (name, path) in &named {
        if path.is_empty() {
            println!("{:<22} {:>8}", name, "unreachable");
            continue;
        }
        print!("{:<22} {:>8}", name, original_edge_count(path, &loaded));
        for (w, ew) in &built {
            let val = path_weight(dag, path, ew)
                .map(|v| render_weight(&v, *w))
                .unwrap_or_else(|| "n/a".to_string());
            let shown = if val.len() > 26 {
                format!("{}…({} digits)", &val[..12], val.len())
            } else {
                val
            };
            print!(" {:>26}", shown);
        }
        // Internal nodes of the original path. None of them is a sink, so
        // their out-degrees are the same in the interval and the original graph.
        let ds = degree_stats(dag, &strip_synthetic(path, &loaded), DegreeKind::Out);
        println!(" {:>10.3} {:>10.3}", ds.mean, ds.std_dev);
    }

    if let Some(dir) = output_dir {
        std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {}", dir, e))?;
        for (name, path) in &named {
            let safe: String = name
                .chars()
                .map(|c| if c.is_alphanumeric() { c } else { '_' })
                .collect();
            let p = format!("{}/{}.txt", dir, safe);
            let mut f =
                BufWriter::new(File::create(&p).map_err(|e| format!("cannot write {}: {}", p, e))?);
            for v in strip_synthetic(path, &loaded) {
                writeln!(f, "{}", dag.labels[v]).map_err(|e| format!("write failed: {}", e))?;
            }
        }
        eprintln!("wrote path files to {}", dir);
    }
    Ok(())
}

fn cmd_coverage(
    input: &InputArgs,
    basket_weights: &[Weighting],
    path_weights: &[Weighting],
    budgets: &[f64],
    exact_rank: bool,
) -> Result<(), String> {
    let rule = if exact_rank {
        TieRule::ExactRank
    } else {
        TieRule::IncludeTies
    };
    let (loaded, topo) = load(input)?;
    let dag: &Dag = &loaded.dag;
    let (s, t) = (loaded.source, loaded.sink);
    let population = loaded.original_nodes;

    // Main path for each path weighting.
    let mut main_paths: Vec<(Weighting, Vec<usize>)> = Vec::new();
    for &w in path_weights {
        let ew = build_weights(dag, &topo, s, t, w);
        let crit = compute_criticality(dag, &topo, s, t, &ew);
        // phi(P, B) is measured over the path's original nodes only.
        main_paths.push((w, strip_synthetic(&crit.main_path(s, t), &loaded)));
    }

    print!("{:<16} {:>8}", "basket", "f");
    for (w, _) in &main_paths {
        print!(" {:>18}", format!("longest[{}]", w.label()));
    }
    println!(" {:>12}", "|B|");

    for &bw in basket_weights {
        let ew = build_weights(dag, &topo, s, t, bw);
        let crit = compute_criticality(dag, &topo, s, t, &ew);
        for &f in budgets {
            let b = select_basket_with(
                original_criticality(&crit.criticality, &loaded),
                f,
                population,
                rule,
            );
            print!("{:<16} {:>8}", bw.label(), f);
            for (_, p) in &main_paths {
                if p.is_empty() {
                    print!(" {:>18}", "n/a");
                } else {
                    print!(" {:>17.1}%", 100.0 * coverage(p, &b));
                }
            }
            println!(" {:>12}", b.nodes.len());
        }
    }
    Ok(())
}
