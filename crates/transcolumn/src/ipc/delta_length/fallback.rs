// Reuse parquet-rs for a different encoding within the same column chunk,
// without reading or decompressing the page again.
use arrow_schema::DataType;
use parquet::{
    arrow::array_reader::{ArrayReader, make_byte_array_reader},
    column::page::{Page, PageIterator, PageMetadata, PageReader},
    errors::Result,
    schema::types::ColumnDescPtr,
};

pub(super) fn reader(
    page: Page,
    desc: ColumnDescPtr,
    ty: DataType,
) -> Result<Box<dyn ArrayReader>> {
    make_byte_array_reader(
        Box::new(Chunk(Some(page))),
        desc,
        Some(ty),
        super::BATCH,
        None,
    )
}

struct Chunk(Option<Page>);
impl PageIterator for Chunk {}
impl Iterator for Chunk {
    type Item = Result<Box<dyn PageReader>>;
    fn next(&mut self) -> Option<Self::Item> {
        self.0
            .take()
            .map(|p| Ok(Box::new(Single(Some(p))) as Box<dyn PageReader>))
    }
}

struct Single(Option<Page>);
impl Iterator for Single {
    type Item = Result<Page>;
    fn next(&mut self) -> Option<Self::Item> {
        self.0.take().map(Ok)
    }
}

impl PageReader for Single {
    fn get_next_page(&mut self) -> Result<Option<Page>> {
        Ok(self.0.take())
    }

    fn peek_next_page(&mut self) -> Result<Option<PageMetadata>> {
        Ok(self.0.as_ref().map(|p| PageMetadata {
            num_levels: Some(p.num_values() as usize),
            num_rows: Some(p.num_values() as usize),
            is_dict: false,
        }))
    }

    fn skip_next_page(&mut self) -> Result<()> {
        self.0 = None;
        Ok(())
    }
}
