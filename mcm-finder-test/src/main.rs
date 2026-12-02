use std::{fs::File, io::Write, path::Path};
use std::fs;
use std::path::PathBuf;


use annolog::CollectorBuilder;
use mcm_finder_lib::{
    dataset::VecDataset,
    logger::SolverEvent,
    solvers::{
        AnnealingStarter::{External, Trivial}, AnnealingTemperature, 
        ConstructiveStrategy, GreedySolver,
        InitialSolver::{Construct, ConstructBeam, Merge, MergeBeam, None},
        Refinements, 
        SimulatedAnnealingSolver,  SolverReport, TempType::Heating,
        ParallelTemperatureCurve, ParallelTemperingSolver,
        AdaptiveAnnealingSolver, AnnealingStarter, Solver
    },
};

use clap::{Parser, Subcommand};
use kdam::{par_tqdm, tqdm};
use miette::{IntoDiagnostic, Result};
use rand::{RngExt, distr::Alphanumeric};
use rayon::iter::{IntoParallelIterator, ParallelIterator};

//mod annealing;
//mod parallel;

use ron::ser::PrettyConfig;

#[derive(Debug, Parser)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
   // ParallelTempering{
   //     #[arg(long)]
   //     group: String,

   //     #[arg(long, value_delimiter = ',', required = true)]
   //     subjects: Vec<i32>,

   //     #[arg(long, default_value_t = 15)]
   //     window_size: i32,
   // },
   // AdaptiveAnnealing{
   //     #[arg(long)]
  //      group: String,

   //     #[arg(long, value_delimiter = ',', required = true)]
   //     subjects: Vec<i32>,

   //     #[arg(long, default_value_t = 15)]
   //     window_size: i32,
   // },
   // Greedy{
   //     #[arg(long)]
   //     group: String,

   //     #[arg(long, value_delimiter = ',', required = true)]
   //     subjects: Vec<i32>,

   //     #[arg(long, default_value_t = 15)]
   //     window_size: i32,
   // },
    #[command(name = "sa")]
    Annealing{
        #[arg(long)]
        group: String,

        #[arg(long, value_delimiter = ',', required = true)]
        subjects: Vec<i32>,

        #[arg(long, default_value_t = 15)]
        window_size: i32,

        #[arg(long, default_value_t = 1000.0)]
        log_start: f64,

        #[arg(long, default_value_t = 100.0)]
        log_end: f64,

        #[arg(long, default_value_t = 0.0001)]
        exp_end: f64,

        #[arg(long, default_value_t = 0.00001)]
        exp_step: f64,
    },

     #[command(name = "adaptive-greedy")]
    AdaptiveAnnealingGreedy {
        #[arg(long)]
        group: String,

        #[arg(long, value_delimiter = ',', required = true)]
        subjects: Vec<i32>,

        #[arg(long, default_value_t = 15)]
        window_size: i32,
    },
     #[command(name = "sa-greedy")]
    AnnealingGreedy {
        #[arg(long)]
        group: String,

        #[arg(long, value_delimiter = ',', required = true)]
        subjects: Vec<i32>,

        #[arg(long, default_value_t = 15)]
        window_size: i32,
    },

}

fn main() -> Result<()> {
    let args = Cli::try_parse().unwrap_or_else(|error| error.exit());

    match args.command {
       // Commands::Greedy{
       //     group,
       //     subjects,
       //     window_size,
       // } => greedy_test(&group, &subjects, window_size)?,
        Commands::Annealing {
            group,
            subjects,
            window_size,
            log_start,
            log_end,
            exp_end,
            exp_step,
        } => sa_test(&group, &subjects, window_size, log_start, log_end, exp_end, exp_step)?,
       // Commands::AdaptiveAnnealing {
       //     group,
       //     subjects,
       //     window_size,
       // } => adaptive_annealing_test(&group, &subjects, window_size)?,
       // Commands::ParallelTempering {
       //     group,
       //     subjects,
       //     window_size,
       // } => parallel_tempering_test(&group, &subjects, window_size)?,

        Commands::AdaptiveAnnealingGreedy {
            group,
            subjects,
            window_size,
        } => aa_greedy_test(&group, &subjects, window_size)?,

        Commands::AnnealingGreedy {
            group,
            subjects,
            window_size,
        } => sa_greedy_test(&group, &subjects, window_size)?,
    };


    Ok(())
}


// Function access data folder and extract data
fn get_epoch_files(
    folder: &Path,    
    prefix: &str,       //suffix for ending or prefix for beginning of file name 
) -> std::io::Result<Vec<PathBuf>> {
        let mut files: Vec<PathBuf> = fs::read_dir(folder)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
		        .and_then(|s| s.to_str())
                .is_some_and(|name| name.starts_with(prefix))}
            ).collect();
        files.sort();
    Ok(files)
}


fn aa_greedy_test( group: &str, subjects: &[i32], window_size: i32,) -> Result<()> {
    for &subject in subjects {
        adaptive_annealing_greedy(subject, window_size, group)?;
    }

    Ok(())
}

fn sa_greedy_test( group: &str, subjects: &[i32], window_size: i32,) -> Result<()> {
    for &subject in subjects {
        annealing_greedy(subject, window_size, group)?;
    }

    Ok(())
}

fn sa_test( group: &str, subjects: &[i32], window_size: i32, log_start:f64, log_end: f64, exp_end: f64, exp_step: f64) -> Result<()> {
    for &subject in subjects {
        sa_subject(subject, window_size, group, log_start, log_end, exp_end, exp_step)?;
    }

    Ok(())
}

fn adaptive_annealing_greedy(subject: i32, window_size: i32, group: &str) -> Result<()> {
    
    // Subject indexing format
    let sub_idx = if group == "glioma" {
        format!("{subject:04}")
    } else if group == "HC" {
        format!("{subject:03}")
    } else {
        panic!("Unknown group: {group}");
    };

    // Data path
    let input_dir = format!(
        "/scratch/users/P103630/data/pp/{group}/binarised/split/concat_window_5k_basis/{window_size:03}/{sub_idx}"
    );

    // File prefix / suffix
    let file_prefix = format!("{group}_{sub_idx}_block_00"); // use suffix .dat when only one subject per folder 

	let datasets = get_epoch_files(Path::new(&input_dir), &file_prefix,).unwrap(); 
	
	datasets
	    .into_par_iter()
	    .try_for_each(|dataset| -> Result<()> {

            //Extract filename without extension
            let stem = dataset.file_stem().unwrap().to_string_lossy();

            //Path for log evidence record
            let adaptive_log_path = format!("/scratch/users/P103630/data/pp/{group}/comms/windows/{sub_idx}/adaptive_annealing/{window_size:03}/{}_{window_size}_sec_log_e.csv", stem);
            let greedy_log_path = format!("/scratch/users/P103630/data/pp/{group}/comms/windows/{sub_idx}/aa_greedy/{window_size:03}/local/del_.01_frac_.01_stag_1000/{}_{window_size}_sec_log_e.csv", stem);

            //Path for MCM result
            let adaptive_result_path = format!("/scratch/users/P103630/data/pp/{group}/comms/windows/{sub_idx}/adaptive_annealing/{window_size:03}/{}_{window_size}_sec_result.ron", stem);
            let greedy_result_path = format!("/scratch/users/P103630/data/pp/{group}/comms/windows/{sub_idx}/aa_greedy/{window_size:03}/local/del_.01_frac_.01_stag_1000/{}_{window_size}_sec_result.ron", stem);

            // Create parent directories 
            std::fs::create_dir_all(Path::new(&adaptive_log_path).parent().unwrap(),);
            std::fs::create_dir_all(Path::new(&greedy_log_path).parent().unwrap(),);
            std::fs::create_dir_all(Path::new(&adaptive_result_path).parent().unwrap(),);
            std::fs::create_dir_all(Path::new(&greedy_result_path).parent().unwrap(),);


        	let (adaptive_collector, adaptive_sender) = 
                CollectorBuilder::<SolverEvent>::new()
			        .with_handler(
				        mcm_finder_lib::logger::AnnealingHandler::with_paths(
                            adaptive_log_path.into(),
                        )
				    )
			        .build();

		    std::thread::spawn(move || adaptive_collector.run());

            let adaptive_report =
                AdaptiveAnnealingSolver::<VecDataset>::from_file(dataset.as_path())?
                    .set_sender(adaptive_sender)
                    .set_starter(Trivial)
                    .set_delta_per_step(0.01)
                    .set_reset_fraction(0.01)
                    .set_stagnation_steps(1000)
                    .solve();

            let adaptive_serialized =
                    ron::ser::to_string_pretty(&adaptive_report, PrettyConfig::default()).unwrap();
            let mut adaptive_file = File::create(&adaptive_result_path).unwrap();
            adaptive_file.write_all(adaptive_serialized.as_bytes()).unwrap();

            let (greedy_collector, greedy_sender) = 
                CollectorBuilder::<SolverEvent>::new()
                    .with_handler(
                        mcm_finder_lib::logger::GreedyHandler::with_paths(
                            greedy_log_path.into(),
                        )
                    )
                    .build();
            std::thread::spawn(move || greedy_collector.run());




            let greedy_report = GreedySolver::from_file(dataset.as_path())?
                .set_sender(greedy_sender)
                .set_initial_solver(
                    mcm_finder_lib::solvers::InitialSolver::External {
                        mcm: adaptive_report.mcm,
                    },
                )
                .set_refinement_sequence(vec![
                    Refinements::Local,
                ])
                .solve();
	
            let greedy_serialized =
                    ron::ser::to_string_pretty(&greedy_report, PrettyConfig::default()).unwrap();
            let mut greedy_file = File::create(&greedy_result_path).unwrap();
            greedy_file.write_all(greedy_serialized.as_bytes()).unwrap();

		    Ok(())
	    })?;

	Ok(())
}

fn annealing_greedy(subject: i32, window_size: i32, group: &str) -> Result<()> {
    
    // Subject indexing format
    let sub_idx = if group == "glioma" {
        format!("{subject:04}")
    } else if group == "HC" {
        format!("{subject:03}")
    } else {
        panic!("Unknown group: {group}");
    };

    // Data path
    let input_dir = format!(
        "/scratch/users/P103630/data/pp/{group}/binarised/split/concat_window_5k_basis/{window_size:03}/{sub_idx}"
    );

    // File prefix / suffix
    let file_prefix = format!("{group}_{sub_idx}_block_00"); // use suffix .dat when only one subject per folder 

	let datasets = get_epoch_files(Path::new(&input_dir), &file_prefix,).unwrap(); 
	
	datasets
	    .into_par_iter()
	    .try_for_each(|dataset| -> Result<()> {

            //Extract filename without extension
            let stem = dataset.file_stem().unwrap().to_string_lossy();

            //Path for log evidence record
            let annealing_log_path = format!("/scratch/users/P103630/data/pp/{group}/comms/windows/{sub_idx}/sa_greedy/{window_size:03}/exp_1_10m_10u/{}_{window_size}_sec_log_e.csv", stem);
            let greedy_log_path = format!("/scratch/users/P103630/data/pp/{group}/comms/windows/{sub_idx}/sa_greedy/{window_size:03}/local_110m10u/{}_{window_size}_sec_log_e.csv", stem);

            //Path for MCM result
            let annealing_result_path = format!("/scratch/users/P103630/data/pp/{group}/comms/windows/{sub_idx}/sa_greedy/{window_size:03}/exp_1_10m_10u/{}_{window_size}_sec_result.ron", stem);
            let greedy_result_path = format!("/scratch/users/P103630/data/pp/{group}/comms/windows/{sub_idx}/sa_greedy/{window_size:03}/local_110m10u/{}_{window_size}_sec_result.ron", stem);

            // Create parent directories 
            std::fs::create_dir_all(Path::new(&annealing_log_path).parent().unwrap(),);
            std::fs::create_dir_all(Path::new(&greedy_log_path).parent().unwrap(),);
            std::fs::create_dir_all(Path::new(&annealing_result_path).parent().unwrap(),);
            std::fs::create_dir_all(Path::new(&greedy_result_path).parent().unwrap(),);

            let (sa_collector, sa_sender) = 
                CollectorBuilder::<SolverEvent>::new()
			        .with_handler(
				        mcm_finder_lib::logger::AnnealingHandler::with_paths(
                            annealing_log_path.into(),
                        )
				    )
			        .build();
		    std::thread::spawn(move || sa_collector.run());

		    let annealing_solver = 
                SimulatedAnnealingSolver::<VecDataset>::from_file(dataset.as_path())?
		            .set_sender(sa_sender)
		            .set_starter(Trivial)
                    .set_temperature(
			            AnnealingTemperature::exponential(1.0, 0.01, 0.00001),
                        //logarithmic(1.0, 0.1)
			            //.then_constant(10_000)
			            //.then_exponential(0.0000001, 0.00001),
                    );
            let annealing_report = annealing_solver.solve();

            let annealing_serialized =
                    ron::ser::to_string_pretty(&annealing_report, PrettyConfig::default()).unwrap();
            let mut annealing_file = File::create(&annealing_result_path).unwrap();
            annealing_file.write_all(annealing_serialized.as_bytes()).unwrap();

            let (greedy_collector, greedy_sender) = 
                CollectorBuilder::<SolverEvent>::new()
                    .with_handler(
                        mcm_finder_lib::logger::GreedyHandler::with_paths(
                            greedy_log_path.into(),
                        )
                    )
                    .build();
            std::thread::spawn(move || greedy_collector.run());




            let greedy_report = GreedySolver::from_file(dataset.as_path())?
                .set_sender(greedy_sender)
                .set_initial_solver(
                    mcm_finder_lib::solvers::InitialSolver::External {
                        mcm: annealing_report.mcm.clone(),
                    },
                )
                .set_refinement_sequence(vec![
                    Refinements::Local,
                ])
                .solve();
	
            let greedy_serialized =
                    ron::ser::to_string_pretty(&greedy_report, PrettyConfig::default()).unwrap();
            let mut greedy_file = File::create(&greedy_result_path).unwrap();
            greedy_file.write_all(greedy_serialized.as_bytes()).unwrap();

		    Ok(())
	    })?;

	Ok(())
}

fn sa_subject(subject: i32, window_size: i32, group: &str, log_start: f64, log_end: f64, exp_end: f64, exp_step: f64) -> Result<()> {
    
    // Subject indexing format
    let sub_idx = if group == "glioma" {
        format!("{subject:04}")
    } else if group == "HC" {
        format!("{subject:03}")
    } else {
        panic!("Unknown group: {group}");
    };

    // Data path
    let input_dir = format!(
        "/scratch/users/P103630/data/pp/{group}/binarised/split/concat_window_5k_basis/{window_size:03}/{sub_idx}"
    );

    // File prefix / suffix
    let file_prefix = format!("{group}_{sub_idx}_block"); // use suffix .dat when only one subject per folder 

    //Parameter_folder
    let param_folder = format!("log_{log_start}_{log_end}_exp_{exp_end}_{exp_step}");

	let datasets = get_epoch_files(Path::new(&input_dir), &file_prefix,).unwrap(); 
	
	datasets
	    .into_par_iter()
	    .try_for_each(|dataset| -> Result<()> {

            //Extract filename without extension
            let stem = dataset.file_stem().unwrap().to_string_lossy();

            //Path for log evidence record
            let log_path = format!("/scratch/users/P103630/data/pp/{group}/comms/windows/{sub_idx}/annealing/{window_size:03}/{param_folder}/{}_{window_size}_sec_log_e.csv", stem);

            //Path for MCM result
            let result_path = format!("/scratch/users/P103630/data/pp/{group}/comms/windows/{sub_idx}/annealing/{window_size:03}/{param_folder}/{}_{window_size}_sec_result.ron", stem);

            // Create parent directories 
            std::fs::create_dir_all(Path::new(&log_path).parent().unwrap(),);
            std::fs::create_dir_all(Path::new(&result_path).parent().unwrap(),);


        	let (collector, sender) = CollectorBuilder::<SolverEvent>::new()
			.with_handler(
				mcm_finder_lib::logger::AnnealingHandler::with_paths(log_path.into(),)
				)
			.build();
		std::thread::spawn(move || collector.run());

		let solver = SimulatedAnnealingSolver::<VecDataset>::from_file(dataset.as_path())?
		.set_sender(sender)
		.set_starter(Trivial)
		.set_temperature(
			AnnealingTemperature::logarithmic(log_start, log_end)
			.then_exponential(exp_end, exp_step),
		);
		let result = solver.solve();
		let serialized =
                ron::ser::to_string_pretty(&result, PrettyConfig::default()).unwrap();

        let mut file = File::create(&result_path).unwrap();
        file.write_all(serialized.as_bytes()).unwrap();
		Ok(())
	})?;

	Ok(())
}
