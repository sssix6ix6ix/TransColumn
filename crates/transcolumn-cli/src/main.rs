use std::{env, process::ExitCode};

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1);
    match (args.next().as_deref(), args.next()) {
        (Some(arg), None) if arg == "--version" => {
            println!("transcolumn {}", transcolumn::VERSION);
        }
        (None, None) => print_help(),
        (Some(arg), None) if arg == "--help" => print_help(),
        _ => {
            eprintln!("Usage: transcolumn [--help | --version]");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

fn print_help() {
    println!("TransColumn converts physical representations of columnar data.");
    println!("This scaffold provides --help and --version.");
}
