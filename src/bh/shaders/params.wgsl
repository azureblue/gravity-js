// Barnes–Hut step parameters (one uniform buffer shared by every kernel).
struct Params {
  n: u32,
  numBlocks: u32,
  dt: f32,
  G: f32,
  eps2: f32,
  invTheta: f32,
  leafSize: u32,  // ropes traversal: nodes with <= leafSize bodies are summed directly
  sortBlocks: u32, // radix sort blocks of SORT_BLOCK keys
};
@group(0) @binding(0) var<uniform> params: Params;
