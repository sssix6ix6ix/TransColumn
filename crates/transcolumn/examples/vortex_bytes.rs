//! Count stored segment bytes per top-level field outside the timed conversion.
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;
use vortex::{
    VortexSessionDefault,
    file::OpenOptionsSessionExt,
    io::{
        runtime::{BlockingRuntime, single::SingleThreadRuntime},
        session::RuntimeSessionExt,
    },
    layout::LayoutChildType,
    session::VortexSession,
};

fn main() -> Result<()> {
    let path = std::env::args_os().nth(1).context("expected FILE.vortex")?;
    let runtime = SingleThreadRuntime::default();
    let session = VortexSession::default().with_handle(runtime.handle());
    let file = runtime.block_on(session.open_options().open_path(path))?;
    let footer = file.footer();
    let mut fields = BTreeMap::<String, u64>::new();
    let mut segments = BTreeMap::new();
    footer.layout().visit_layouts(|layout| {
        if let Some(LayoutChildType::Field(name)) = layout
            .path()
            .iter()
            .find(|step| matches!(step, LayoutChildType::Field(_)))
        {
            for id in layout.segment_ids() {
                segments.insert(**id as usize, name.clone());
            }
        }
        Ok(())
    })?;
    ensure!(
        segments.len() == footer.segment_map().len(),
        "unassigned Vortex segments"
    );
    for (index, name) in segments {
        let segment = footer
            .segment_map()
            .get(index)
            .context("invalid segment ID")?;
        *fields.entry(name.to_string()).or_default() += u64::from(segment.length);
    }
    println!("{}", serde_json::to_string(&fields)?);
    Ok(())
}
