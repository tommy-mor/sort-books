//! Shared heart of sort-books: sentence splitting, the batch pair dealer,
//! rank centrality, and the binary vote log. Pure Rust with no
//! dependencies so the same code runs natively in the sorter and as
//! WebAssembly in the visualizer.

pub mod pair;
pub mod ranking;
pub mod rng;
pub mod text;
pub mod votelog;

pub use ranking::Ranker;
pub use rng::Rng;
pub use votelog::Vote;
