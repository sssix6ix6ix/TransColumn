use std::process::Command;

#[test]
fn prints_version() {
    let output = Command::new(env!("CARGO_BIN_EXE_transcolumn"))
        .arg("--version")
        .output()
        .expect("run transcolumn --version");

    assert!(output.status.success());
    assert_eq!(
        String::from_utf8(output.stdout).expect("UTF-8 version output"),
        concat!("transcolumn ", env!("CARGO_PKG_VERSION"), "\n"),
    );
}
