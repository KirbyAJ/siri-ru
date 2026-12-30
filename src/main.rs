//! `siri-ru`, the command line.  Everything it does is in the `siri_ru` library; this is
//! only the entry point.

fn main() {
    if let Err(e) = siri_ru::cli::run() {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}
