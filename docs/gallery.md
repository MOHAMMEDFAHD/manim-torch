# Gallery

Short films, each one file in the `gallery/` folder of the repository.
Every number a film shows is computed by PyTorch when it renders, and its
subtitles are saved next to the video as a WebVTT caption file. Each film has
a Colab notebook where you check the same ideas with real PyTorch and draw
your own version.

## T.01 Tensor as an n-dimensional array

![T.01 Tensor as an n-dimensional array](_static/gallery/t01_tensor.gif)

Build a tensor one rank at a time, from a single number to a stack of tables, and pick one element at each rank to see that rank is the number of indices. Then see an empty tensor, a batch of images as rank 4, and the one dtype and one device every element shares.

- Film: [`gallery/t01_tensor.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t01_tensor.py), scene `TensorFilm`
- Notebook: [`notebooks/t01_tensor.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t01_tensor.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t01_tensor.ipynb)

## T.02 Creation sequences

![T.02 Creation sequences](_static/gallery/t02_creation.gif)

Values drop one by one onto a number line, each with its index: `torch.arange(0, 1, 0.25)` gives start + i * step and stops before 1, and its count, ceil(1 / 0.25) = 4, is worked out. `arange(5)` gives int64 and `arange(0.0, 5)` float32. `torch.linspace(0, 1, 5)` includes both ends with a step of 1 / 4, and asking for 4 or 2 values changes the step. `torch.logspace(0, 3, 4)` bunches up on a linear axis and spreads evenly on a log one, and base 2 doubles instead. With a float step, arange can include its end: `arange(1, 1.3, 0.1)` has four values ending at 1.3, because (1.3 - 1) / 0.1 is 3.0000000000000004; linspace, or whole numbers divided by 10, avoid it. Then the edge cases, `eye`, `full` and the `_like` functions drawn as grids, and position encodings: positions from arange, frequencies from a logspace, and the fast and slow waves they make.

- Film: [`gallery/t02_creation.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t02_creation.py), scene `CreationFilm`
- Notebook: [`notebooks/t02_creation.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t02_creation.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t02_creation.ipynb)

## T.03 Shape, rank and number of elements

![T.03 Shape, rank and number of elements](_static/gallery/t03_shape.gif)

The cells of a (2, 3, 4) tensor are counted one dimension at a time, 4, then 3 × 4 = 12, then 2 × 3 × 4 = 24, which is numel; `torch.Size` reads one size, and negative dims count from the end. The same 24 numbers take other shapes with `reshape`, where -1 works out one size; PyTorch refuses (5, 5), and refuses two -1s. A row (1, 3) and a column (3, 1) hold the same three numbers, but adding them gives nine. squeeze, unsqueeze and flatten move sizes without touching a number, and squeeze(1) on a size-3 dim silently does nothing. A dim of size 0 empties the tensor, while a 0-dim tensor of shape () holds one number, because a product of no sizes is 1, and has no len. It ends with the parameters of a linear layer and their bytes, a batch of images unpacked, checked and flattened, and a conv layer's 448 parameters counted by hand.

- Film: [`gallery/t03_shape.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t03_shape.py), scene `ShapeFilm`
- Notebook: [`notebooks/t03_shape.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t03_shape.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t03_shape.ipynb)

## T.04 Strides and memory layout

![T.04 Strides and memory layout](_static/gallery/t04_strides.gif)

Memory is one row of numbers, and strides are the rule for reading it. Find `x[1, 2, 3]` in three jumps, see what each stride counts, then read the same memory from an offset, with a step, and with overlapping windows that turn a 1-D convolution into a matrix product. Then `channels_last` for images, and why NumPy's strides are eight times bigger.

- Film: [`gallery/t04_strides.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t04_strides.py), scene `StridesFilm`
- Notebook: [`notebooks/t04_strides.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t04_strides.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t04_strides.ipynb)

## T.05 Views: reshape, transpose, permute

![T.05 Views: reshape, transpose, permute](_static/gallery/t05_views.gif)

Wire two grids, `A` and `A.T`, to one row of memory and see that a transpose redraws the wires and moves no data. Write through one view and read it in the other, watch `view` refuse and `contiguous()` copy, tell `reshape(3, 2)` apart from a transpose, and move an image batch from `(N, H, W, C)` to `(N, C, H, W)` with `permute`.

- Film: [`gallery/t05_views.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t05_views.py), scene `ViewsFilm`
- Notebook: [`notebooks/t05_views.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t05_views.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t05_views.ipynb)

## T.06 Basic indexing and slicing

![T.06 Basic indexing and slicing](_static/gallery/t06_slicing.gif)

`y = x[2:9:3]` on a ribbon of ten memory cells: the pointer starts at address 2 and hops 3 at a time to 5 and 8, three values because ceil(7 / 3) is 3, and y is wired to those cells with stride (3,) and offset 2, sharing x's memory, while a clone gets stride (1,) and memory of its own. Writing -1 into y[0] changes x[2], because a slice is a view, not a copy, and `x[2:5] = 0` writes into x on purpose. Left-out parts, negative indices, a stop past the end and an empty slice follow, then PyTorch refusing negative steps and `flip` reversing by copying. On a 3 x 4 grid, an integer removes an axis, a column hops a whole row, None adds an axis, and the address of `M[1:, ::2][1, 1]` is worked out by hand as 4 + 4 + 2 = 10. It ends with inputs and targets for next-token prediction and the last time step of a sequence model, all views.

- Film: [`gallery/t06_slicing.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t06_slicing.py), scene `SlicingFilm`
- Notebook: [`notebooks/t06_slicing.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t06_slicing.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t06_slicing.ipynb)

## T.07 Gather, scatter and advanced indexing

![T.07 Gather, scatter and advanced indexing](_static/gallery/t07_gather.gif)

x, idx and the output side by side: each output cell reads the column its index names, so `torch.gather(x, 1, idx)` fetches 12 for cell (0, 0) and both cells of row 1 read 21. With dim=0 the index picks a row instead, and an index past the end stops with an error. Reversing the arrows gives `scatter_add`, where two arrows landing on one cell add up to 2, and that is exactly gather's gradient. Indexing with a list of columns copies, unlike a slice, so writing into the result leaves x alone, while assigning with a list or a mask writes into x. Two index lists are read as pairs, and broadcasting them, `index_select` and `take_along_dim` match the rest. Plain `scatter` with a repeated index loses a value, and a boolean mask returns a flat copy. It ends with an embedding lookup, whose gradient is a scatter_add, and cross-entropy picking each target's log-probability with gather.

- Film: [`gallery/t07_gather.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t07_gather.py), scene `GatherFilm`
- Notebook: [`notebooks/t07_gather.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t07_gather.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t07_gather.ipynb)

## T.08 Broadcasting

![T.08 Broadcasting](_static/gallery/t08_broadcasting.gif)

Line shapes up from the right and watch size-1 dims stretch with stride 0 and no copies, as when `nn.Linear` adds its bias to a batch. Compare `expand` with `repeat`, stretch both sides into an outer product, and see the bias gradient add up over the batch. Then the cases PyTorch refuses, and a silent bug it doesn't: predictions of shape (N,) against targets of shape (N, 1).

- Film: [`gallery/t08_broadcasting.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t08_broadcasting.py), scene `BroadcastingFilm`
- Notebook: [`notebooks/t08_broadcasting.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t08_broadcasting.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t08_broadcasting.ipynb)

## T.09 Concatenate, stack and split

![T.09 Concatenate, stack and split](_static/gallery/t09_cat_stack.gif)

Two 2 x 3 slabs, one holding 0 to 5 and one holding 10 to 15. `torch.cat` joins them along an axis they already have, so dim 0 gives (4, 3) and dim 1 gives (2, 6); a slab of another length joins too, since only the joined axis may differ, and an int and a float are promoted to float32. `torch.stack` puts them on a new axis, (2, 2, 3), which is unsqueeze plus cat, and stacking along dim 1 pairs up their rows. `split` cuts by a size or a list of sizes that must add up, and returns views, while cat copies, so growing a tensor with cat in a loop copies 5050 rows where one cat copies 100. `chunk(x, 4)` on six numbers gives only three pieces, and `tensor_split` gives exactly four. It ends with batching by stacking, a U-Net skip connection, and q, k and v cut from one projection with chunk.

- Film: [`gallery/t09_cat_stack.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t09_cat_stack.py), scene `CatStackFilm`
- Notebook: [`notebooks/t09_cat_stack.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t09_cat_stack.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t09_cat_stack.ipynb)

## T.10 Element-wise and special functions

![T.10 Element-wise and special functions](_static/gallery/t10_elementwise.gif)

Five inputs go through the graph of erf one by one, each down to the axis, up to the curve and across to its own output, so the output has the input's shape. The curve changes to exp, gammaln (infinite at 0, -1 and -2) and ndtr. Two-input functions pair numbers by position, and exp of an int tensor returns float32. The Jacobian of erf is diagonal, so backward is one multiply per number, worked out by hand: at x = 0 an upstream 2 times 2/√π gives 2.26. `p * torch.log(p)` gives nan where p is 0, and `torch.special.xlogy` gives log 2. Overflow makes inf and a bad domain makes nan, and `log1p`, `expm1` and `softplus` keep the answers that the plain formulas lose. It ends with GELU as x times ndtr(x), and binary cross-entropy from logits, which gives the true loss of 200 where the sigmoid version is clamped at 100.

- Film: [`gallery/t10_elementwise.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t10_elementwise.py), scene `ElementwiseFilm`
- Notebook: [`notebooks/t10_elementwise.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t10_elementwise.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t10_elementwise.ipynb)

## T.11 Reductions along an axis

![T.11 Reductions along an axis](_static/gallery/t11_reductions.gif)

Watch cells slide together and fold into one number along dim 0, dim 1 and every axis. See why `keepdim=True` matters, including a square matrix where leaving it out gives a wrong answer with no error. Then `max` and `argmax`, the gradients of sum and max, variance with `correction` 1 and 0, and per-channel means as BatchNorm computes them.

- Film: [`gallery/t11_reductions.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t11_reductions.py), scene `ReductionsFilm`
- Notebook: [`notebooks/t11_reductions.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t11_reductions.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t11_reductions.ipynb)

## T.12 Scans (prefix operations)

![T.12 Scans (prefix operations)](_static/gallery/t12_scans.gif)

Eight input bars and the running total built from them bar by bar: each bar of `cumsum` is the one before it plus one more input, ending at 31. `torch.diff` takes the totals back but drops the first input, and `prepend=0` gives all eight back. The sum of any stretch is the difference of two totals, worked out by hand: 23 - 4 = 19 = 4 + 1 + 5 + 9. `cumsum - x` is the exclusive scan, which gives the start offsets of packed sequences; on a grid, dim 0 and dim 1 run the total down columns or along rows; and flip, cumsum, flip runs it from the end. A parallel scan reaches the same totals in three rounds, adding the value 1, 2 and 4 places back. cummax and cumprod keep other running results, and `logcumsumexp` stays finite where log(cumsum(exp)) overflows. It ends with nucleus sampling, and position ids counted from an attention mask.

- Film: [`gallery/t12_scans.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t12_scans.py), scene `ScanFilm`
- Notebook: [`notebooks/t12_scans.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t12_scans.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t12_scans.ipynb)

## T.13 Sorting, top-k and quantiles

![T.13 Sorting, top-k and quantiles](_static/gallery/t13_sort.gif)

Six bars with their indices: `sort` puts them in order and each index travels with its bar, so the two 1s keep their order under `stable=True`. argsort of the indices gives each value's rank, worked out by hand for x[0]. On a grid, `sort(dim=1)` sorts each row, and `gather` fetches the values back with the indices. `topk(2)` takes the two largest; `largest=False`, `kthvalue` and `descending=True` pick the other way, and asking for 7 of 6 values is an error. A slider for q reads quantiles off the sorted bars at position q (n - 1), on the straight line between neighbours. `median()` gives 3 where `quantile(0.5)` gives 3.5, because median is the `lower` interpolation. nan sorts last and spoils median, and `nanmedian` skips it. It ends with top-k sampling, the gradient of topk, and a mixture-of-experts router sending each token to its top 2 experts.

- Film: [`gallery/t13_sort.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t13_sort.py), scene `SortFilm`
- Notebook: [`notebooks/t13_sort.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t13_sort.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t13_sort.ipynb)

## T.14 Comparison, where and clamp

![T.14 Comparison, where and clamp](_static/gallery/t14_where.gif)

Two curves, x and 0.1x, and the mask x > 0 lighting a strip under the axis: `torch.where` takes the first where the mask is True and the second where it is False, so the two become one leaky ReLU. Masks combine with `&`, `|` and `~`, count with `sum`, and Python's `and` raises an error on them; with one argument, where gives the positions of the Trues. The gradient of where is worked out by hand: each element takes the slope of the branch it came from, so x.grad is [0.1, 0.1, 0.1, 1, 1]. `clamp` holds y = x between rails at -1 and 1, with gradient 1 between them and 0 outside; the rails can be tensors, and rails the wrong way round turn every value into max. `where(x > 0, sqrt(x), 0)` still gives a nan gradient at x = -1, because both branches run. Floats compare with `isclose`, which is not symmetric. It ends with ReLU as a clamp, PPO's clipped ratio, and attention masking with `masked_fill`, where a row with nothing allowed gives nan.

- Film: [`gallery/t14_where.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t14_where.py), scene `WhereFilm`
- Notebook: [`notebooks/t14_where.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t14_where.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t14_where.ipynb)

## T.15 Sliding windows

![T.15 Sliding windows](_static/gallery/t15_unfold.gif)

A yellow frame three cells wide slides over a ribbon of seven numbers, two cells at a time, and drops a row into W at every stop. Wires from W to memory show cells 2 and 4 read twice: `unfold(0, 3, 2)` is a view with strides (2, 1), and the address of W[1, 2] is worked out by hand. The step sets how many windows fit and a step of 3 leaves the last cell out. Then `W.add_(1)` adds 2 to the shared cells without a warning, the gradient counts the overlaps, `as_strided` builds the same view by hand, a 1-D convolution is windows times a kernel, and two unfolds cut an image into patches.

- Film: [`gallery/t15_unfold.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t15_unfold.py), scene `UnfoldFilm`
- Notebook: [`notebooks/t15_unfold.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t15_unfold.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t15_unfold.ipynb)

## T.16 Histograms, bincount and unique

![T.16 Histograms, bincount and unique](_static/gallery/t16_histogram.gif)

Twelve samples rain onto a number line, then drop into four buckets that grow into bars of 2, 4, 4 and 2. A sample on an edge goes right, but 4.0 stays in the last bin, which keeps both ends. With `density=True` the shape stays and the scale changes, and with eight narrow bins the heights add up to 2 while the areas add up to 1. A thousand normal samples sit under the bell curve. Then the samples a range drops, `histc`, `bincount` with weights and `minlength`, `unique` against `unique_consecutive`, `bucketize`, whose default puts an edge value in the left bin, and class weights for an imbalanced dataset.

- Film: [`gallery/t16_histogram.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t16_histogram.py), scene `HistogramFilm`
- Notebook: [`notebooks/t16_histogram.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t16_histogram.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t16_histogram.ipynb)

## T.17 Type promotion and dtypes

![T.17 Type promotion and dtypes](_static/gallery/t17_dtypes.gif)

The dtypes are laid out as a map in four families, bool, integer, floating and complex, and the higher family wins: int64 plus a Python 1.5 climbs to the default float32. float16 and bfloat16 can't hold each other, so their arrows meet at float32, and two number lines near 1000 show why: float16 has a number every 0.5, bfloat16 only every 4. A zero-dim 1000 added to an int8 tensor stays int8 and wraps to -23, and float16 plus 1e5 becomes inf. Then true and floor division, in-place ops, casts that cut toward zero, and loss scaling for float16 gradients.

- Film: [`gallery/t17_dtypes.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t17_dtypes.py), scene `DtypeFilm`
- Notebook: [`notebooks/t17_dtypes.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t17_dtypes.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t17_dtypes.ipynb)

## L.01 Dot product, cosine similarity, cross product

![L.01 Dot product, cosine similarity, cross product](_static/gallery/l01_dot_product.gif)

Compute a dot product from its parts, then see it as the length of a times b's shadow. Turn b and watch PyTorch's value go from positive through zero to negative, stretch b to see why a big dot product doesn't mean "alike", and strip out length with cosine similarity. Then a zero vector and the `eps` guard, attention scores as dot products of a query with its keys, and the cross product as a vector at right angles with the area as its length.

- Film: [`gallery/l01_dot_product.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l01_dot_product.py), scene `DotProductFilm`
- Notebook: [`notebooks/l01_dot_product.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l01_dot_product.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l01_dot_product.ipynb)

## L.02 Outer and Kronecker products

![L.02 Outer and Kronecker products](_static/gallery/l02_outer.gif)

A column a and a row b sit at the edges of an empty grid, and every cell fills with one product, a[i] times b[j]. Each row turns out to be a multiple of b, so PyTorch finds rank 1, and in the plane every vector lands on the line through a. Then why `a * b` is an error and `a[:, None] * b` is not, a matrix product as a sum of outer products, the weight gradient of a linear layer as the outer product of the error and the input, LoRA's low-rank updates, and `torch.kron`, where each entry of A opens into a scaled copy of B.

- Film: [`gallery/l02_outer.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l02_outer.py), scene `OuterFilm`
- Notebook: [`notebooks/l02_outer.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l02_outer.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l02_outer.ipynb)

## L.03 A matrix as a linear map

![L.03 A matrix as a linear map](_static/gallery/l03_linear_map.gif)

Watch î and ĵ land on the columns of A and every other vector follow, then check linearity with numbers. Apply one map after another to get the single matrix `A @ B`, see why two `nn.Linear` layers with nothing between them collapse into one, and why a bias makes `nn.Linear` affine. Then a rotation, a scaling, and a projection that sends î and ĵ to the same point.

- Film: [`gallery/l03_linear_map.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l03_linear_map.py), scene `LinearMapFilm`
- Notebook: [`notebooks/l03_linear_map.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l03_linear_map.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l03_linear_map.ipynb)

## L.04 Matrix multiplication and batching

![L.04 Matrix multiplication and batching](_static/gallery/l04_matmul.gif)

Watch a row of A turn to lie along a column of B, pair up and sum into one entry of the product, then fill the other three. See the inner sizes cancel and the error when they don't. Shear then turn in one plane and the single matrix `R @ S` in another, the other order, and why `*` is not the matrix product. Then matmul's rules for 1-D tensors, a batch of products with `bmm`, matmul broadcasting the batch dims, `nn.Linear` as `addmm`, attention scores, the cost 2·m·n·K as a block of cubes counted by `FlopCounterMode`, and `multi_dot` picking the cheap grouping.

- Film: [`gallery/l04_matmul.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l04_matmul.py), scene `MatmulFilm`
- Notebook: [`notebooks/l04_matmul.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l04_matmul.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l04_matmul.ipynb)

## L.05 Einsum and tensor contraction

![L.05 Einsum and tensor contraction](_static/gallery/l05_einsum.gif)

Tensors as nodes and indices as legs. In `ij,jk->ik` the shared leg j joins and disappears, with real values and C[0, 1] = 28 worked out. The trace is a leg that loops back. In attention scores, d is summed while b and h, shared but kept, pass through as batch indices. A chain of three matrices costs 400,000 or 40,000,000 FLOPs depending on the pairing, and without opt_einsum `torch.einsum` goes left to right.

- Film: [`gallery/l05_einsum.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l05_einsum.py), scene `EinsumFilm`
- Notebook: [`notebooks/l05_einsum.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l05_einsum.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l05_einsum.ipynb)

## L.06 Vector norms

![L.06 Vector norms](_static/gallery/l06_vector_norms.gif)

Measure (3, -4) three ways: 7 along the grid, 5 straight, 4 by its biggest part, and see two norms disagree about which of two vectors is longer. Slide p and watch the unit ball turn from a circle into a diamond and a square, then cave in to a star below p = 1, where the triangle inequality fails. Grow L1 and L2 balls until they touch a line to see why L1 gives zero weights. Then the gradient of each norm, the zero vector and the `eps` in `F.normalize`, and norms along a dim.

- Film: [`gallery/l06_vector_norms.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l06_vector_norms.py), scene `VectorNormsFilm`
- Notebook: [`notebooks/l06_vector_norms.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l06_vector_norms.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l06_vector_norms.ipynb)

## L.07 Matrix norms and the condition number

![L.07 Matrix norms and the condition number](_static/gallery/l07_condition.gif)

The unit circle becomes an ellipse whose long semi-axis is ‖A‖₂ = σmax. The spectral, Frobenius and nuclear norms are built from the same two singular values, and `matrix_norm` with no `ord` turns out to be Frobenius: 10 for the 100 x 100 identity, whose 2-norm is 1. An error disc around b, pulled back through A⁻¹, becomes a thin ellipse, and the worst relative error grows by exactly κ = 4.98. A nearly singular family pushes κ from 6.85 to 4000.

- Film: [`gallery/l07_condition.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l07_condition.py), scene `ConditionFilm`
- Notebook: [`notebooks/l07_condition.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l07_condition.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l07_condition.ipynb)

## L.08 Determinant and log-determinant

![L.08 Determinant and log-determinant](_static/gallery/l08_determinant.gif)

Watch the unit square become a parallelogram of area 5, with ad - bc, PyTorch's LU product and the eigenvalues all agreeing. A mirror gives area -1 and the square changes colour; B then A gives areas 2 then 10, so det(AB) = det A · det B; a singular matrix squashes the square to a line. Then 500 dimensions, where det overflows to inf for 2·I and underflows to 0 for the easy-to-invert 0.5·I, and slogdet keeps both finite.

- Film: [`gallery/l08_determinant.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l08_determinant.py), scene `DeterminantFilm`
- Notebook: [`notebooks/l08_determinant.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l08_determinant.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l08_determinant.ipynb)

## L.09 Linear systems and the inverse

![L.09 Linear systems and the inverse](_static/gallery/l09_solve.gif)

Two lines cross at (0.8, 1.4), and the same numbers turn out to be the weights that mix the columns of A into b. A moves the grid and carries x to b; A⁻¹ moves it back. On the 10 x 10 Hilbert matrix, `inv(A) @ b` leaves a residual about 1e11 times larger than `torch.linalg.solve`. Two nearly parallel lines show a change of 0.01 in b moving x from (1, 1) to (0, 2), and a singular matrix shows `solve` raising while `solve_ex` reports.

- Film: [`gallery/l09_solve.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l09_solve.py), scene `SolveFilm`
- Notebook: [`notebooks/l09_solve.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l09_solve.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l09_solve.ipynb)

## L.10 LU factorization with partial pivoting

![L.10 LU factorization with partial pivoting](_static/gallery/l10_lu.gif)

Gaussian elimination on a 3 x 3 matrix, one step at a time: the largest pivot is swapped up and recorded in P, each multiplier clears a number below the pivot and moves into L, and what is left is U. `torch.linalg.lu` returns the same three matrices, and P L U gives back A. A pivot of 1e-20 shows why PyTorch swaps rows even when no pivot is zero: without the swap, x comes out (0, 1) instead of (1, 1). Then the determinant read off U, a singular matrix, `lu_factor` and `lu_solve` for many right-hand sides, and the LU weights of Glow.

- Film: [`gallery/l10_lu.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l10_lu.py), scene `LUFilm`
- Notebook: [`notebooks/l10_lu.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l10_lu.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l10_lu.ipynb)

## L.11 Cholesky factorization

![L.11 Cholesky factorization](_static/gallery/l11_cholesky.gif)

A = [[4, 2], [2, 3]] and its ellipse, then L built entry by entry: 2, 1 and √2. As a map, L scales and then shears, and the unit circle lands on A's ellipse; 400 standard normal samples become a cloud with covariance close to A. [[1, 2], [2, 1]] has only positive entries but is not positive-definite: Cholesky reaches the square root of -3, and `cholesky_ex` reports info = 2. Then a semi-definite matrix and the jitter fix, `cholesky_solve`, the log-determinant, and `MultivariateNormal`.

- Film: [`gallery/l11_cholesky.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l11_cholesky.py), scene `CholeskyFilm`
- Notebook: [`notebooks/l11_cholesky.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l11_cholesky.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l11_cholesky.ipynb)

## L.12 QR factorization

![L.12 QR factorization](_static/gallery/l12_qr.gif)

Three skewed columns in 3-D become three directions at right angles: each loses its shadows on the directions found so far, and the shadow lengths fill R. A Householder mirror sends a1 to (-2.24, 0, 0), which is why `torch.linalg.qr` returns the same Q and R up to column signs. On the 10 x 10 Hilbert matrix, classical Gram-Schmidt's Q is not orthogonal at all, while Householder's is to the last digit.

- Film: [`gallery/l12_qr.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l12_qr.py), scene `QRFilm`
- Notebook: [`notebooks/l12_qr.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l12_qr.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l12_qr.ipynb)

## L.13 Eigenvalues and eigenvectors

![L.13 Eigenvalues and eigenvectors](_static/gallery/l13_eigen.gif)

Find the arrows a matrix keeps on their lines and see it become a plain stretch along them, then see that any multiple of an eigenvector works. Apply the matrix again and again to watch every arrow turn toward the largest eigenvalue, the reason gradients explode or vanish through repeated weights. Then a rotation's complex eigenvalues, a shear with one direction for a repeated eigenvalue, and why the gradient of `eigh` blows up.

- Film: [`gallery/l13_eigen.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l13_eigen.py), scene `EigenFilm`
- Notebook: [`notebooks/l13_eigen.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l13_eigen.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l13_eigen.ipynb)

## L.14 Power iteration

![L.14 Power iteration](_static/gallery/l14_power_iteration.gif)

A unit vector is multiplied by A = [[2, 1], [1, 2]] and scaled back to length 1, again and again; a trail shows it swinging onto the eigenvector (1, 1)/√2 while vᵀAv climbs to 3. On a log scale the error is a straight line, falling by λ2 / λ1 = 1/3 a step: 15 steps to one in a million, against 316 when the eigenvalues are 2.05 and 1.95. For eigenvalues 3 and -4 it finds -4, flipping sign at every step, and with eigenvalues 1 and -1 it never settles. It ends with `spectral_norm`, which does one step per forward pass.

- Film: [`gallery/l14_power_iteration.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l14_power_iteration.py), scene `PowerIterationFilm`
- Notebook: [`notebooks/l14_power_iteration.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l14_power_iteration.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l14_power_iteration.ipynb)

## L.15 Singular value decomposition and rank

![L.15 Singular value decomposition and rank](_static/gallery/l15_svd.gif)

The unit circle under a 2 x 2 matrix, taken apart: Vᵀ turns it by -40.9°, Σ stretches it by 2.7 and 0.463, and U turns it by 22.5°, landing exactly on the ellipse A makes. Then a 96 x 96 picture rebuilt from 1, 2, 5, 10 and 23 rank-1 layers, with the spectral error equal to the first singular value left out each time. `matrix_rank` counts the values above a tolerance, drawn on the bar chart, and a noisy rank-2 matrix shows why rank needs a threshold.

- Film: [`gallery/l15_svd.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l15_svd.py), scene `SVDFilm`
- Notebook: [`notebooks/l15_svd.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l15_svd.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l15_svd.ipynb)

## L.16 Pseudoinverse and least squares

![L.16 Pseudoinverse and least squares](_static/gallery/l16_pinv.gif)

Six points and a line, with each squared miss drawn as a square: two poor lines, then the best one from `torch.linalg.lstsq`, which shrinks the total area to 1.07. The same problem in 3-D: b = (1, 3, 2) projected onto the plane of A's columns, landing at (1.5, 2, 2.5), with the residual perpendicular, so Aᵀr = 0 and the normal equations follow. Solving those equations directly squares the condition number and loses five digits on a polynomial fit. Then `pinv` picking the shortest of many answers, and `rtol` dropping a tiny singular value instead of inverting it. A linear readout fitted in one call ends it.

- Film: [`gallery/l16_pinv.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l16_pinv.py), scene `PinvFilm`
- Notebook: [`notebooks/l16_pinv.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l16_pinv.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l16_pinv.ipynb)

## L.17 Matrix exponential and powers

![L.17 Matrix exponential and powers](_static/gallery/l17_matrix_exp.gif)

The field A x for a quarter-turn generator, and a point carried round a circle by e^(tA); at t = π/4, `torch.linalg.matrix_exp` gives the 45 degree rotation. Then the whole grid flowing: a rotation, a spiral sink with eigenvalues -0.25 ± i, and a shear where A² = 0. `torch.exp` works entry by entry and is not e^A. e^(A+B) differs from e^A e^B when A and B don't commute, while det e^X = e^(trace X) always holds. The raw series is fine for a small A and nearly three times wrong for a big one. Powers of the Fibonacci matrix, and an orthogonal layer built with `matrix_exp`, end it.

- Film: [`gallery/l17_matrix_exp.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l17_matrix_exp.py), scene `MatrixExpFilm`
- Notebook: [`notebooks/l17_matrix_exp.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l17_matrix_exp.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l17_matrix_exp.ipynb)

## D.01 The derivative and finite differences

![D.01 The derivative and finite differences](_static/gallery/d01_derivative.gif)

Watch a secant on sin x turn into the tangent as h shrinks, with its slope reaching cos 1, the number autograd puts in `x.grad`. A central difference gets much closer at the same h: its error falls 100 times per step against 10. Then `torch.gradient` on 13 samples, weaker at the edges and better with `edge_order=2`, and the error against h from 1 to 1e-16 on log scales: slopes 1 and 2, then round-off taking over, which is why smaller h is not always better and why `gradcheck` works in float64.

- Film: [`gallery/d01_derivative.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d01_derivative.py), scene `DerivativeFilm`
- Notebook: [`notebooks/d01_derivative.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d01_derivative.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d01_derivative.ipynb)

## D.02 Partial and directional derivatives

![D.02 Partial and directional derivatives](_static/gallery/d02_directional.gif)

Slice the surface z = x² + 3xy with a vertical plane through (1, 2): along x the slice has slope 8, along y slope 3, and turned to u = (0.6, 0.8) slope 7.2, which `torch.func.jvp` computes and ∇f · u matches. Then the slope for every direction, a wave whose top is |∇f| = 8.54 along ∇f, steeper than either axis; forward mode against reverse mode; a u of length 2 doubling the answer; and |x| + |y| at its corner, where ∇f · u no longer gives the slope.

- Film: [`gallery/d02_directional.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d02_directional.py), scene `DirectionalFilm`
- Notebook: [`notebooks/d02_directional.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d02_directional.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d02_directional.ipynb)

## D.03 Gradient and gradient fields

![D.03 Gradient and gradient fields](_static/gallery/d03_gradient.gif)

Draw ∇f as an arrow at every point of a stretched bowl and see each arrow cross its contour at a right angle. A probe turns u round a point while a bar shows D_u f, peaking at |∇f| along ∇f. Then the surprise: -∇f misses the way to the minimum by 36°. In code, `backward()` fills `x.grad`, which adds up over two calls until `zero_()`, refuses a non-scalar output, and `torch.func.grad` does the same as a function. Eight steps against the arrows zigzag down the bowl, a first look at gradient descent.

- Film: [`gallery/d03_gradient.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d03_gradient.py), scene `GradientFilm`
- Notebook: [`notebooks/d03_gradient.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d03_gradient.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d03_gradient.ipynb)

## D.04 The Jacobian matrix

![D.04 The Jacobian matrix](_static/gallery/d04_jacobian.gif)

Bend an (r, θ) grid into arcs and rays with the polar map, then zoom in on one cell: magnified by 1/h, its image straightens until it matches J applied to the square, with the gap shrinking in step with h. J is built entry by entry, its columns the sides of that parallelogram; det J = r is the area factor and the bent cell's area ratio tends to it, while at r = 0 det J is 0. `jacrev` builds rows and `jacfwd` columns, and a map from 3 numbers to 2 has a 2 x 3 Jacobian: outputs first.

- Film: [`gallery/d04_jacobian.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d04_jacobian.py), scene `JacobianFilm`
- Notebook: [`notebooks/d04_jacobian.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d04_jacobian.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d04_jacobian.ipynb)

## D.05 The Hessian and curvature

![D.05 The Hessian and curvature](_static/gallery/d05_hessian.gif)

A bowl, a dome and a saddle, all with ∇f = 0 at the centre, told apart only by the signs of their Hessian's eigenvalues. On the twisted saddle 2xy the eigenvectors find the diagonal directions where the surface bends up and down. The quadratic model of cos x · cos y hugs the true curve near the point and drifts away farther out, its error growing about a thousand times for ten times the distance. Then a zero eigenvalue the test can't decide, a narrow valley whose eigenvalue ratio of 25 makes gradient descent crawl, and the 4 TB a full Hessian would take for a million parameters.

- Film: [`gallery/d05_hessian.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d05_hessian.py), scene `HessianFilm`
- Notebook: [`notebooks/d05_hessian.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d05_hessian.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d05_hessian.ipynb)

## D.06 The computational graph

![D.06 The computational graph](_static/gallery/d06_graph.gif)

The code runs line by line beside an empty canvas, and the graph grows with it: the leaves x and w, then x · w, sin and + x with their values. x feeds two nodes. The nodes are relabelled with the names PyTorch gives them, MulBackward0, SinBackward0, AddBackward0 and AccumulateGrad, and the arrows turn round to follow next_functions. `y.backward()` walks them back, and x.grad is the sum of its two paths, 2.88 + 1 = 3.88, which is then worked out by hand. A second backward is refused because the graph was freed. Each node saves the values its gradient needs, so changing one in place breaks backward, and only leaves keep a .grad. Gradients add up over two backward calls, 3.88 to 7.76, which is why training loops call `zero_grad`. It ends with `no_grad` and `detach` recording nothing, and an if that records a different graph on each call.

- Film: [`gallery/d06_graph.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d06_graph.py), scene `GraphFilm`
- Notebook: [`notebooks/d06_graph.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d06_graph.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d06_graph.ipynb)

## D.07 The multivariate chain rule

![D.07 The multivariate chain rule](_static/gallery/d07_chain_rule.gif)

y = exp(sin(x²)) at x = 0.5: three local derivatives appear one at a time, and their product matches x.grad. A small network's three Jacobian blocks, 1 × 3, 3 × 4 and 4 × 5, multiply to the Jacobian jacrev gives for the whole chain; grouped from the output side the product costs 64 flops, from the input side 150, and at width 1000 about 500 times more. The Jacobian of one tanh layer is worked out by hand as diag(1 − tanh²(Av)) · A, and `backward(gradient=...)` computes a row times that Jacobian without building it. In the diamond y = x² · sin x, the two paths' products add up to x.grad; `detach` cuts one path, and x · x · x is three paths adding to 3x². It ends with ten layers that each scale by 0.1, whose gradient vanishes to 1e-10, and the same layers with a residual connection, where an extra path keeps it at 2.594.

- Film: [`gallery/d07_chain_rule.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d07_chain_rule.py), scene `ChainRuleFilm`
- Notebook: [`notebooks/d07_chain_rule.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d07_chain_rule.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d07_chain_rule.ipynb)

## D.08 Reverse-mode differentiation

![D.08 Reverse-mode differentiation](_static/gallery/d08_reverse_mode.gif)

Record `y = sin(x * w) + x` and see what each node saves for later, then walk back from y one backward function at a time, with x collecting gradients from two paths. See the graph freed after backward, `.grad` adding up when backward runs twice, and a vector output where backward needs `v` and returns `vᵀJ`, one row of the Jacobian at a time. Then one backward filling every parameter of a layer.

- Film: [`gallery/d08_reverse_mode.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d08_reverse_mode.py), scene `ReverseModeFilm`
- Notebook: [`notebooks/d08_reverse_mode.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d08_reverse_mode.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d08_reverse_mode.ipynb)

## D.09 Forward mode and dual numbers

![D.09 Forward mode and dual numbers](_static/gallery/d09_forward_mode.gif)

Dual numbers a + a′ε with ε² = 0: multiplying two of them strikes out the ε² term and leaves the product rule, and sin leaves the chain rule. x² + 3x at x = 2 is worked out by hand, (2 + ε)² + 3(2 + ε) = 10 + 7ε, and 7 is f′(2). f(x) = (x0 · x1, sin x0) runs at x = (1, 2) with each node holding value + tangent·ε: seeding v = e₁ gives the first column of the Jacobian, e₂ the second, and v = (1, 1) their sum. `torch.func.jvp` is exact, unlike a finite difference, which a smaller h only helps until float32 loses the digits. Forward mode fills J column by column and reverse mode row by row; one pass per input against one per output. A map from 1 number to 1000 gets its whole Jacobian from one jvp, and a tangent of the wrong shape is refused. It ends with how a softmax changes with its temperature, every class from one jvp.

- Film: [`gallery/d09_forward_mode.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d09_forward_mode.py), scene `ForwardModeFilm`
- Notebook: [`notebooks/d09_forward_mode.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d09_forward_mode.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d09_forward_mode.ipynb)

## D.10 Backpropagation through a small network

![D.10 Backpropagation through a small network](_static/gallery/d10_backprop_mlp.gif)

One example forward and backward through a 3-5-3 network: δ at the output, each gradient as δ times a value, δ sent back through the weights, and one SGD step. Then a batch of 4, where the gradients become Δᵀ times the inputs and the bias gradient is δ summed over the batch; tanh saturating on large inputs; and gradients shrinking layer by layer in a 10-layer tanh network.

- Film: [`gallery/d10_backprop_mlp.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d10_backprop_mlp.py), scene `BackpropFilm`
- Notebook: [`notebooks/d10_backprop_mlp.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d10_backprop_mlp.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d10_backprop_mlp.ipynb)

## D.11 Graph control: leaves, accumulation, detach and no-grad

![D.11 Graph control: leaves, accumulation, detach and no-grad](_static/gallery/d11_graph_control.gif)

A leaf w with its .grad drawn as a bucket: three calls to `(2 * w).backward()` fill it to 2, 4 and 6, because backward adds rather than replaces, and `zero_grad()` empties it to None (or to 0 with `set_to_none=False`). Four micro-batches, each loss divided by 4, add up to the full-batch gradient, and the scaling is worked out by hand on four numbers: 2.5 then 15, where forgetting the division gives 30. `z = (w · w).detach() · w` cuts one path, so w.grad is 1 instead of 3. detach shares memory, so writing into the detached tensor changes the original. Only leaves keep a .grad unless `retain_grad()` is called, and an int tensor can't require grad at all. `no_grad`, `enable_grad` inside it, and `inference_mode` control recording. It ends with freezing the first layer of a small network with `requires_grad_(False)`, leaving 4 of 19 numbers to train.

- Film: [`gallery/d11_graph_control.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d11_graph_control.py), scene `GraphControlFilm`
- Notebook: [`notebooks/d11_graph_control.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d11_graph_control.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d11_graph_control.ipynb)

## D.12 Custom autograd functions and gradient checking

![D.12 Custom autograd functions and gradient checking](_static/gallery/d12_gradcheck.gif)

A custom `torch.autograd.Function` for softmax, with its backward written by hand, and `gradcheck` building its Jacobian twice: row by row from the backward, one vector-Jacobian product per basis vector, and column by column from ±ε nudges that never call the backward. Every cell is compared within atol + rtol·|J|, and the largest gap is tiny. A backward written as if softmax were elementwise matches the diagonal and fails six of nine cells, and the same correct backward fails in float32 because rounding swamps the nudge. Two cells of diag(y) − y yᵀ are worked out by hand, and each row of J adds up to 0. A backward that returns one gradient too many is refused, and gradcheck needs an input that requires grad. `gradgradcheck` checks the second derivative. It ends with a straight-through estimator, which rounds in forward and passes the gradient through unchanged, so gradcheck fails it on purpose.

- Film: [`gallery/d12_gradcheck.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d12_gradcheck.py), scene `GradcheckFilm`
- Notebook: [`notebooks/d12_gradcheck.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d12_gradcheck.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d12_gradcheck.ipynb)

## D.13 Higher-order derivatives and Hessian-vector products

![D.13 Higher-order derivatives and Hessian-vector products](_static/gallery/d13_hessian_vector.gif)

With `create_graph=True` the backward of f = x³ is recorded as new nodes, and a second backward runs through them: 12, then 6. Without it, the second call fails. For f(x, y) = x²y + y³, the gradient arrow moves as the point slides along v, and the difference quotient approaches Hv = (2, 2), computed three ways. A table of n² against n shows why nobody builds the Hessian, and the WGAN-GP gradient penalty trains through a gradient.

- Film: [`gallery/d13_hessian_vector.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d13_hessian_vector.py), scene `HessianVectorFilm`
- Notebook: [`notebooks/d13_hessian_vector.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d13_hessian_vector.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d13_hessian_vector.ipynb)

## D.14 Numerical integration

![D.14 Numerical integration](_static/gallery/d14_integration.gif)

sin x on [0, π], whose exact area is 2, and four trapezoids under it: `torch.trapezoid` gives 1.89612, and the same number is worked out by hand as h (y₀/2 + y₁ + y₂ + y₃ + y₄/2). Doubling n four times divides the error by about 4 each time, not 2, because the error goes like h², and Simpson's rule on the same five points is more than 20 times closer. `cumulative_trapezoid` traces the running integral beside 1 − cos x. Under sin x the trapezoids come in low, and under eˣ they overshoot, because the sign of the error follows f″. Forgetting x makes trapezoid assume a spacing of 1; with x the points may be uneven, and `dim` integrates a batch of curves at once. It ends with the gradient weights h/2, h, …, h/2, ROC-AUC as a trapezoid sum, and a check that a density integrates to 1 with variance 1.

- Film: [`gallery/d14_integration.py`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d14_integration.py), scene `IntegrationFilm`
- Notebook: [`notebooks/d14_integration.ipynb`](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d14_integration.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d14_integration.ipynb)

## Render a film

From the repository root, after installing the package:

```bash
manim -qm gallery/t04_strides.py StridesFilm
```

`-qm` renders at 720p. Use `-ql` for a quick 480p check or `-qh` for 1080p.
The video and its `.vtt` captions are written under `media/videos/`.

## Build the files for the website

`scripts/build_web.py` renders every film and writes what the project website
needs into `web/<film_id>/`: `video.mp4`, `poster.png` (the moment the film marks with `mark_poster()`),
`captions.vtt` and `trace.json` (every value the film shows, see
[Trace files](trace_schema.md)). It also writes `web/index.json`, which lists
the films.

```bash
python scripts/build_web.py                  # all films at 1080p
python scripts/build_web.py --quality l      # a quick 480p build
python scripts/build_web.py --only l03_linear_map
python scripts/build_web.py --trace-only     # traces only, no rendering
```

## Notebooks

Each film has a Colab notebook in `notebooks/`. It checks the same ideas with
real PyTorch and ends with a short scene that draws your own tensor. See
`notebooks/README.md` for how to run them.
