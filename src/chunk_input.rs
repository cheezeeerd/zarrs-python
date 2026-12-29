use std::sync::atomic::{AtomicBool, Ordering};

use zarrs::array::{
    ArrayBytesRaw, BytesPartialDecoderTraits, CodecError, CodecOptions, StoragePartialDecoder,
};
use zarrs::storage::{ReadableStorage, StorageError, StoreKey, byte_range::ByteRangeIterator};

/// Record whether the store key was present before the codec fills missing data.
/// In particular, a missing inner chunk does not mean the shard itself is missing.
pub(crate) struct ChunkInput {
    decoder: StoragePartialDecoder,
    present: AtomicBool,
}

impl ChunkInput {
    pub(crate) fn new(storage: ReadableStorage, key: StoreKey) -> Self {
        Self {
            decoder: StoragePartialDecoder::new(storage, key),
            present: AtomicBool::new(false),
        }
    }

    pub(crate) fn present(&self) -> bool {
        self.present.load(Ordering::Relaxed)
    }
}

impl BytesPartialDecoderTraits for ChunkInput {
    fn exists(&self) -> Result<bool, StorageError> {
        let present = self.decoder.exists()?;
        self.present.store(present, Ordering::Relaxed);
        Ok(present)
    }

    fn size_held(&self) -> usize {
        self.decoder.size_held()
    }

    fn partial_decode_many(
        &self,
        decoded_regions: ByteRangeIterator,
        options: &CodecOptions,
    ) -> Result<Option<Vec<ArrayBytesRaw<'_>>>, CodecError> {
        let bytes = self.decoder.partial_decode_many(decoded_regions, options)?;
        self.present.store(bytes.is_some(), Ordering::Relaxed);
        Ok(bytes)
    }

    fn supports_partial_decode(&self) -> bool {
        self.decoder.supports_partial_decode()
    }
}
