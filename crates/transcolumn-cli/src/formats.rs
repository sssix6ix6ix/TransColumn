use std::io::{self, Write};
use transcolumn::routing::Capabilities;

const USAGE: &str = "Для доступных пар запустите `transcolumn convert INPUT OUTPUT --from ВХОД --to ВЫХОД` с именами из строки и столбца. Для чтения `pg-copy` добавьте схему, например `--schema id:INTEGER`. Для `hdf5` укажите `--dataset /group/data`, для `safetensors` укажите `--tensor NAME`, для записи `zarr` — размер чанка, например `--chunks 1024x32`.";

pub(super) fn show(mut output: impl Write) -> io::Result<()> {
    write!(output, "{USAGE}\n\n{Capabilities}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cli, Command, FileFormat};
    use clap::Parser;
    use std::path::Path;

    #[test]
    fn readme_matches_current_cli() {
        let mut output = Vec::new();
        show(&mut output).unwrap();
        let generated = String::from_utf8(output).unwrap();
        let readme = include_str!("../../../README.md");
        let (_, block) = readme.split_once("<!-- formats:start -->\n").unwrap();
        let (table, _) = block.split_once("<!-- formats:end -->").unwrap();
        assert_eq!(
            table, generated,
            "refresh the block with transcolumn formats"
        );
        for name in generated.split("--example ").skip(1) {
            let name = name.split_ascii_whitespace().next().unwrap();
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../transcolumn/examples");
            assert!(
                dir.join(format!("{name}.rs")).is_file()
                    || dir.join(name).join("main.rs").is_file(),
                "missing example {name}"
            );
        }
    }

    fn example(input: &str, output: &str, from: FileFormat, to: FileFormat) -> String {
        let snippet = |prefix: &str| USAGE.split('`').find(|s| s.starts_with(prefix)).unwrap();
        let template = snippet("transcolumn ");
        let mut command = template.replace("ВХОД", input).replace("ВЫХОД", output);
        if from == FileFormat::PostgresCopy {
            command.push(' ');
            command.push_str(snippet("--schema "));
        }
        if from == FileFormat::SafeTensors || to == FileFormat::SafeTensors {
            command.push(' ');
            command.push_str(snippet("--tensor "));
        }
        if from == FileFormat::Hdf5 || to == FileFormat::Hdf5 {
            command.push(' ');
            command.push_str(snippet("--dataset "));
        }
        if to == FileFormat::Zarr {
            command.push(' ');
            command.push_str(snippet("--chunks "));
        }
        command
    }

    #[test]
    fn advertised_invocations_parse() {
        assert!(matches!(
            Cli::try_parse_from(["transcolumn", "formats"])
                .unwrap()
                .command,
            Some(Command::Formats)
        ));
        for &(input, from) in FileFormat::NAMES {
            for &(output, to) in FileFormat::NAMES {
                if from.preferred_route(to).is_none() {
                    continue;
                }
                let command = example(input, output, from, to);
                let args = Cli::try_parse_from(command.split_ascii_whitespace()).unwrap();
                let Some(Command::Convert(args)) = args.command else {
                    panic!("{command}")
                };
                assert_eq!((args.from, args.to), (Some(from), Some(to)));
            }
        }
    }
}
