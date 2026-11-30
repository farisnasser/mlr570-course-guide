:::plain
**The flow:** why not flatten the image $\to$ ANN neuron vs convolutional neuron $\to$ full-depth filters and activation maps $\to$ depth, stride, padding $\to$ the output-size formula $\to$ parameter sharing $\to$ ReLU $\to$ dilation $\to$ pooling $\to$ the FC layer and flattening $\to$ FC as convolution $\to$ sizing patterns $\to$ worked example $\to$ LeNet, AlexNet, VGG, Inception, ResNet $\to$ end-to-end example.
:::

:::add Added note
**How these notes are built.** The core CNN theory follows the Stanford convolutional-network notes used during study: local connectivity, full-depth filters, activation maps, stride, padding, parameter sharing, dilation, pooling, FC conversion, and practical layer-sizing patterns. The architecture-history section is deliberately restricted to the MLR570 scope: LeNet-5, AlexNet, VGG, GoogLeNet/Inception, and ResNet. The goal is not to memorize disconnected formulas; every shape and parameter-count formula is derived from the geometry of what the filters are actually doing.
:::

| | |
|---|---|
| **Core object:** | input/output **volumes**, not flat vectors |
| **Main operation:** | local dot product with a **shared** filter |
| **Key hyperparameters:** | filter size $F$, stride $S$, padding $P$, number of filters $K$ |
| **Typical block:** | CONV $\to$ ReLU $\to$ POOL |
| **Classifier transition:** | feature volume $\to$ flatten/global aggregation $\to$ FC head |

## 5.1.1 Zoom Out First: What a CNN Is Doing

A regular fully connected neural network expects a feature vector. A CNN is designed for data that has meaningful **spatial structure**, especially images. For a color image,

$$X\in\mathbb R^{H\times W\times C}$$

where $H$ is height, $W$ is width, and $C$ is the number of channels. For RGB, $C = 3$.

A CNN does not begin by destroying this structure. Instead, it repeatedly asks a local question:

$$\text{“What pattern is present in this small region?”}$$

It learns small filters that scan the image. Each filter produces a spatial map showing where its learned pattern appears strongly.

:::def Keep this flow in mind
The high-level classification pipeline is

$$\begin{gathered}\text{image} \to \text{CONV} \to \text{ReLU} \to \text{POOL} \to \cdots \to \text{feature volume}\\ \to \text{flatten / aggregate} \to \text{FC classifier}\end{gathered}$$

The convolutional part **learns spatial features**. The fully connected part uses those extracted features to make the final prediction.
:::

### Why not flatten the raw image immediately?

Suppose an image is $224\times224\times3$. Flattening gives

$$224\cdot224\cdot3 = 150{,}528$$

input numbers. A fully connected layer with 1000 neurons would already require roughly

$$150{,}528\times1000 \approx 1.5\times10^8$$

weights in one layer. More importantly, flattening removes the built-in notion that neighboring pixels are spatial neighbors. (Shuffle the pixels in the same fixed order for every image and an FC network wouldn’t notice; the picture would be destroyed for us.)

CNNs attack both problems with two ideas:

$$\boxed{\text{local connectivity}} \qquad\text{and}\qquad \boxed{\text{parameter sharing}}.$$

## 5.1.2 From an ANN Neuron to a Convolutional Neuron

The easiest way to understand a convolutional layer is to connect it directly to the neuron you already know (§4.2.2). For a standard ANN neuron,

$$z = \mathbf w^T\mathbf x + b.$$

The neuron takes several input values, multiplies each by a weight, sums them, adds a bias, and produces one scalar. A convolutional neuron does the same thing, except its $\mathbf x$ is only a **local patch** of the input volume.

:::fig two-neurons
:::

:::add Intuition
Every scalar in a convolutional feature map can be thought of as **one neuron’s activation**. Different spatial neurons look at different input patches, but neurons in the same feature map **reuse the same filter weights**. This is the CNN version of a neuron: local input, dot product, bias, scalar output.
:::

## 5.1.3 Filters, Full Depth, and Activation Maps

### The filter is small spatially but spans the full input depth

Let the input volume be

$$X\in\mathbb R^{W_1\times H_1\times D_1}.$$

A filter with spatial size $F\times F$ has shape

$$\boxed{K^{(q)}\in\mathbb R^{F\times F\times D_1}}$$

The filter is local in width and height, but it extends through **all $D_1$ input channels**. For an RGB image with $D_1 = 3$ and $F = 5$,

$$\boxed{\text{one filter has shape } 5\times5\times3.}$$

It therefore contains

$$5\cdot5\cdot3 = 75$$

learnable weights, plus one bias.

:::add Added clarification
**Do not mix up inputs and parameters.** At one spatial position, this filter *sees* 75 input values from the image patch. The model *learns* 75 matching filter weights plus one bias. Those same weights are reused when the filter moves elsewhere.
:::

### One filter creates one 2D activation map

At a spatial position $(i,j)$, the filter produces one scalar:

$$\boxed{Y^{(q)}_{i,j} = \sum_{u=1}^F\sum_{v=1}^F\sum_{c=1}^{D_1}K^{(q)}_{u,v,c}\,X_{i+u-1,\,j+v-1,\,c} + b_q}$$

(It is just $\mathbf w^T\mathbf x + b$ with the $F\cdot F\cdot D_1$ patch values and the filter weights both flattened into vectors.) Sliding that same filter across the spatial dimensions produces a 2D activation map $Y^{(q)}$.

$$\boxed{\text{one filter} \longrightarrow \text{one activation map}}$$

If the layer has $K$ filters, it produces $K$ activation maps and stacks them in depth:

$$\boxed{D_2 = K.}$$

:::fig conv-layer
:::

:::cap
A convolutional layer: each full-depth filter produces one 2D activation map; stacking all maps creates the output depth.
:::

:::ex One filter on real numbers
A $3\times6$ single-channel input with a vertical step from bright (1) to dark (0), and a $3\times3$ vertical-edge filter, $b = 0$, $S = 1$, $P = 0$:

$$X = \begin{bmatrix}1&1&1&0&0&0\\1&1&1&0&0&0\\1&1&1&0&0&0\end{bmatrix}, \qquad K = \begin{bmatrix}1&0&-1\\1&0&-1\\1&0&-1\end{bmatrix}.$$

Each output is (sum of the patch’s left column) $-$ (sum of its right column). Sliding across:

$$\text{cols }1\text{–}3: 3 - 3 = 0, \quad \text{cols }2\text{–}4: 3 - 0 = 3, \quad \text{cols }3\text{–}5: 3 - 0 = 3, \quad \text{cols }4\text{–}6: 0 - 0 = 0.$$

So $Y = \begin{bmatrix}0 & 3 & 3 & 0\end{bmatrix}$ (size $\frac{6-3}{1} + 1 = 4$ wide, $\frac{3-3}{1} + 1 = 1$ tall). The map lights up exactly where the edge is, and stays 0 on the flat regions.
:::

:::viz conv | Move the filter or press slide. Change $S$ and $P$ and watch the output size formula; switch to the 8×8 shape to try other filters.
:::

### What does a filter learn?

The filter weights are **not fixed edge templates** supplied by us. They are trainable parameters (learned by backprop, §4.2.10). During learning, some filters may become sensitive to oriented edges or color transitions in early layers — like the $K$ above, but found from data. Deeper layers combine lower-level responses into more complex patterns.

## 5.1.4 Spatial Arrangement: Depth, Stride, and Zero Padding

Once we know what one filter computes, the next question is: how many output neurons are there, and how are they arranged? Three hyperparameters control the output volume:

$$\boxed{\text{number of filters } K, \qquad \text{stride } S, \qquad \text{zero padding } P.}$$

### Output depth

The output depth is simply the number of filters:

$$\boxed{D_2 = K.}$$

At one spatial location, the $K$ values stacked in depth are responses of $K$ different filters to the **same** local neighborhood.

### Stride

Stride is how far the filter moves after each evaluation.

$$S = 1 \Rightarrow \text{move one pixel}, \qquad S = 2 \Rightarrow \text{jump two pixels}.$$

A larger stride samples fewer positions and therefore produces a smaller spatial output.

:::fig stride
:::

:::cap
Same width-3 filter, two strides on a width-7 input. Overlap is normal. Stride determines how densely the filter samples the input. (Counts from the formula below: $\frac{7-3}{1}+1 = 5$, $\frac{7-3}{2}+1 = 3$.)
:::

### Zero padding

Padding adds a border of zeros around the input. If $P = 1$, one zero is added to each side of a spatial dimension. The effective spatial size becomes

$$W_1 + 2P.$$

Padding gives us control over output size and prevents the spatial volume from shrinking too quickly.

### Deriving the output-size formula

Along one spatial dimension, after padding there are $W_1 + 2P$ positions. A filter of width $F$ occupies $F$ of them, so the available distance for its starting point is

$$W_1 + 2P - F.$$

If we jump by stride $S$, the number of jumps is

$$\frac{W_1 + 2P - F}{S}.$$

We add 1 because the initial placement counts as an output position. Therefore

:::def Output size of a convolutional layer
$$W_2 = \frac{W_1 - F + 2P}{S} + 1, \qquad H_2 = \frac{H_1 - F + 2P}{S} + 1.$$

Together with $D_2 = K$,

$$W_1\times H_1\times D_1 \xrightarrow[K\text{ filters}]{F,\,S,\,P} W_2\times H_2\times K.$$
:::

(Same “fence-post” count as cutting a rope: the gaps between start positions, plus the first one.)

### Same-size convolution when $S = 1$

A common design goal is $W_2 = W_1$ with stride 1. Set

$$W_1 = W_1 - F + 2P + 1.$$

Cancel $W_1$:

$$2P = F - 1.$$

Hence

$$\boxed{P = \frac{F - 1}{2}}$$

for odd $F$. Therefore a $3\times3$ filter commonly uses $P = 1$; a $5\times5$ filter commonly uses $P = 2$. (That’s also why filters are odd-sized: an odd $F$ has a center pixel and an integer $P$.)

:::def Core mathematical result
A very common convolutional-layer setting is

$$\boxed{F = 3, \quad S = 1, \quad P = 1.}$$

It preserves width and height while allowing the filters to transform the representation.
:::

### Stride constraints

The expression

$$\frac{W_1 - F + 2P}{S} + 1$$

should produce an integer in the intended architecture. For example,

$$W_1 = 10, \quad F = 3, \quad P = 0, \quad S = 2$$

gives

$$\frac{10 - 3}{2} + 1 = 4.5,$$

which means the filter does not tile the spatial dimension neatly. In practice, input size, padding, or stride is adjusted so the dimensions work cleanly. (Two clean fixes here: $F = 4$ gives $\frac{10-4}{2}+1 = 4$, or $W_1 = 11$ gives $\frac{11-3}{2}+1 = 5$. Libraries that allow uneven sizes just round down and drop the leftover border.)

## 5.1.5 Parameter Sharing: Why CNNs Do Not Explode in Size

Suppose an input is $227\times227\times3$ and the first convolution uses 96 filters of size $11\times11\times3$, stride 4. The spatial output is

$$\frac{227 - 11}{4} + 1 = 55.$$

Therefore the output volume is

$$\boxed{55\times55\times96.}$$

There are $55\cdot55\cdot96 = 290{,}400$ scalar output activations. But these are **not** 290,400 independent sets of weights.

One filter contains

$$11\cdot11\cdot3 = 363$$

weights and one bias, so 364 parameters. The same 364 parameters are reused at every one of the $55\times55$ spatial positions of that feature map. With 96 filters,

$$\boxed{\text{parameters} = 96(11\cdot11\cdot3 + 1) = 34{,}944.}$$

Without sharing, each of the 290,400 neurons would need its own 364 parameters: $290{,}400\times364\approx1.06\times10^8$. Sharing cuts that by a factor of $55\cdot55 = 3025$.

:::add Intuition
If a filter learns to respond to a vertical edge, there is no reason to learn a different vertical-edge detector for the top-left and bottom-right of an image. Parameter sharing means: **learn the detector once, then apply it everywhere**.
:::

### General parameter-count formula

For $K$ filters of size $F\times F\times D_1$,

$$\boxed{\#\text{weights} = F^2D_1K}$$

and there is one bias per filter:

$$\boxed{\#\text{biases} = K.}$$

Hence

$$\boxed{\#\text{parameters} = K(F^2D_1 + 1).}$$

Notice that $W_2$ and $H_2$ do not appear. Moving the filter to more spatial locations creates more **activations**, not more parameter sets.

:::add Added note
**What sharing does to backprop.** One weight $K_{u,v,c}$ is used at every spatial position, so it has many paths to the loss. By the sum-over-paths rule (§4.2.10), its gradient is the **sum** of the contributions from all $W_2\times H_2$ positions:

$$\frac{\partial L}{\partial K_{u,v,c}} = \sum_{i,j}\frac{\partial L}{\partial Y_{i,j}}\,X_{i+u-1,\,j+v-1,\,c}.$$

Same pattern as $\delta\cdot(\text{input})$ from §4.2.10, just added up over every place the filter was applied.
:::

## 5.1.6 Where ReLU Fits: We Are Still Inside the Convolutional Network

A convolution produces pre-activation values. We normally apply a nonlinearity such as ReLU (§4.2.9) elementwise:

$$\boxed{A = \text{ReLU}(Z), \qquad \text{ReLU}(z) = \max(0, z).}$$

This happens while the data is still a spatial volume. **There is no flattening yet.** ReLU changes values, never the shape: $Z$ and $A$ are both $W_2\times H_2\times K$. (And the reason it’s needed is the same as §4.2.4: a convolution is linear, so stacked convolutions without activations collapse into one convolution.)

:::fig cnn-pipeline
:::

:::cap
ReLU and pooling operate on feature volumes. Flattening happens later, when we choose to transition to a fully connected classifier.
:::

## 5.1.7 Dilated Convolution: Larger Context Without a Larger Filter

A dilated convolution inserts gaps between filter applications. In one dimension, a size-3 filter normally computes

$$w_0x_0 + w_1x_1 + w_2x_2.$$

With dilation 2, it computes

$$\boxed{w_0x_0 + w_1x_2 + w_2x_4.}$$

The number of learned weights is unchanged, but the filter covers a wider effective region. In general, a size-$F$ filter with dilation $d$ spans

$$F_{\text{eff}} = d(F - 1) + 1$$

inputs: $F = 3$, $d = 2$ gives $F_{\text{eff}} = 5$ (positions 0 to 4). Use $F_{\text{eff}}$ in place of $F$ in the output-size formula.

:::fig dilation
:::

:::cap
Dilation increases the receptive field without increasing the number of filter weights.
:::

## 5.1.8 Pooling: Spatial Downsampling Without Learned Weights

Pooling is commonly inserted between convolutional blocks to reduce spatial resolution. It operates **independently on each depth slice**, so the depth remains unchanged. For a pooling window of spatial size $F$ and stride $S$,

$$\boxed{W_2 = \frac{W_1 - F}{S} + 1, \qquad H_2 = \frac{H_1 - F}{S} + 1, \qquad D_2 = D_1.}$$

Pooling usually uses no padding and introduces **no learnable parameters**. (It’s the conv formula with $P = 0$, and $D_2 = D_1$ instead of $K$, because there are no filters, just a fixed rule applied per slice.)

### Max pooling

With $F = 2$ and $S = 2$,

$$\begin{bmatrix}1&1&2&4\\5&6&7&8\\3&2&1&0\\1&2&3&4\end{bmatrix} \longrightarrow \begin{bmatrix}6&8\\3&4\end{bmatrix}$$

because each output keeps the maximum value in its $2\times2$ region.

:::fig maxpool
:::

:::cap
Max pooling with a $2\times2$ window and stride 2. The operation is repeated separately on every depth slice.
:::

:::add Intuition
Max pooling says: “within this small region, I care more that a feature is **strongly present** than about its exact pixel location.” It reduces compute and gives some tolerance to small translations. (In backprop, the gradient flows only to the winner of each window — the max acts like a switch, the same way ReLU gates in §4.2.10 Stage E.)
:::

### Average pooling

Average pooling replaces the maximum with the mean. For

$$\begin{bmatrix}1&2\\3&8\end{bmatrix},$$

max pooling returns 8, while average pooling returns

$$\frac{1 + 2 + 3 + 8}{4} = 3.5.$$

On the $4\times4$ slice above, average pooling would give $\begin{bmatrix}3.25&5.25\\2&2\end{bmatrix}$.

:::viz pool | Hover an output cell to see its window. Switch between max and average, and try other window sizes and strides.
:::

## 5.1.9 The Fully Connected Layer and When Flattening Happens

A fully connected layer has the usual ANN structure:

$$\boxed{\mathbf z = W\mathbf x + \mathbf b.}$$

The transition from convolutional blocks to an FC classifier often requires turning a feature volume into a vector. If the final convolutional representation has shape

$$4\times4\times64,$$

then flattening gives

$$\boxed{\mathbf x_{FC}\in\mathbb R^{1024}.}$$

Those 1024 extracted feature values become the input features to the ordinary neural network classifier — from here on it’s exactly §4.2 (forward pass, softmax, cross-entropy, backprop).

:::def Important caution
Flattening is **not** what happens after every convolution. CONV, ReLU, and POOL all operate while the representation is still a spatial tensor $H\times W\times C$. Flattening is a later architectural choice when moving to an FC head.
:::

## 5.1.10 Converting Fully Connected Layers to Convolutional Layers

A useful Stanford observation is that an FC layer can be viewed as a special convolution whose filter covers the **entire** current spatial input.

Suppose the input to an FC layer is $7\times7\times512$ and the FC layer has 4096 neurons. The equivalent convolution uses

$$\boxed{4096 \text{ filters of size } 7\times7\times512.}$$

Each filter covers the full spatial volume, so the output is

$$1\times1\times4096.$$

(Check with the formula: $\frac{7 - 7 + 0}{1} + 1 = 1$. And the parameter count matches: $4096(7\cdot7\cdot512 + 1)$ is exactly an FC layer with $7\cdot7\cdot512 = 25{,}088$ inputs and 4096 outputs.)

A later FC layer operating on $1\times1\times4096$ can be represented using $1\times1$ convolutional filters.

:::add Intuition
FC-to-CONV conversion does not change the function if the weights are reshaped appropriately. It changes how we interpret and apply the computation spatially, which can make the network capable of processing larger images efficiently in a **sliding fashion**. (Feed a bigger image and the “FC” filters just slide, giving a grid of class scores instead of one.)
:::

## 5.1.11 Practical CNN Layer-Sizing Patterns

The Stanford notes emphasize design patterns that make CNN dimensions easier to reason about.

### Input sizes that downsample cleanly

Inputs are often chosen so that width and height can be halved repeatedly by pooling or strided operations. Common examples include 32, 64, 96, 224, 384, and 512. (Each has many factors of 2: $224 = 2^5\cdot7$ halves five times to $7$, which is where the $7\times7\times512$ above comes from.)

### Prefer small convolutional filters

A common pattern is

$$\boxed{3\times3 \text{ filters}, \quad S = 1, \quad P = 1.}$$

This preserves spatial size in convolutional layers. Spatial downsampling is then handled deliberately by pooling layers, often

$$\boxed{2\times2 \text{ pooling}, \quad S = 2.}$$

This gives a clean division of labor:

$$\boxed{\text{CONV transforms features; POOL reduces spatial size.}}$$

### Why padding helps beyond shape bookkeeping

Without padding, every valid convolution shrinks the image and border information disappears quickly. Padding allows early layers to preserve spatial dimensions and gives edge pixels more opportunities to influence later features. (A corner pixel sits in only one $3\times3$ window without padding; a center pixel sits in nine.)

### Memory can force compromises

Early feature maps can be very large. For example, a $224\times224\times64$ activation volume contains more than three million values ($224\cdot224\cdot64 = 3{,}211{,}264$), and they all have to be stored for the backward pass. Architectures may therefore downsample earlier or use larger strides when memory/compute constraints matter.

## 5.1.12 A Complete Shape and Parameter Worked Example

Suppose

$$X\in\mathbb R^{32\times32\times3}$$

and a convolutional layer uses

$$K = 16, \qquad F = 3, \qquad S = 1, \qquad P = 1.$$

**Step 1: filter shape.** Each filter spans the full input depth:

$$\boxed{3\times3\times3}$$

**Step 2: spatial output.**

$$W_2 = \frac{32 - 3 + 2(1)}{1} + 1 = 32, \qquad H_2 = 32.$$

**Step 3: output depth.**

$$D_2 = K = 16.$$

Hence

$$\boxed{Y\in\mathbb R^{32\times32\times16}.}$$

**Step 4: parameter count.** One filter has

$$3\cdot3\cdot3 = 27$$

weights plus one bias. Sixteen filters give

$$\boxed{16(27 + 1) = 448 \text{ parameters}.}$$

**Step 5: add pooling.** Apply $2\times2$ max pooling with stride 2:

$$32\times32\times16 \to 16\times16\times16.$$

Pooling adds no trainable parameters.

:::ex Compare: the same job as an FC layer
Mapping $32\cdot32\cdot3 = 3072$ inputs to $32\cdot32\cdot16 = 16{,}384$ outputs with a fully connected layer would take $3072\cdot16{,}384 + 16{,}384\approx5.0\times10^7$ parameters. The convolution does it with 448.
:::

## 5.1.13 CNN Architecture History Required for MLR570

The mechanics above explain what a convolutional layer does. The architectures below show how researchers assembled those ingredients into increasingly effective networks. This section is intentionally limited to the models included in the professor’s CNN architecture tour.

### LeNet-5 (1998): the basic blueprint

LeNet-5 demonstrated that learned convolutional features could replace hand-crafted image pipelines for digit recognition. A typical flow is

$$\boxed{32\times32 \text{ grayscale} \to \text{Conv } 5\times5 \to \text{AvgPool} \to \text{Conv } 5\times5 \to \text{AvgPool} \to \text{FC layers} \to \text{output.}}$$

The important ideas are the ones we have already learned:

- local receptive fields;
- shared convolutional weights;
- progressive spatial downsampling;
- a final fully connected classifier after feature extraction.

(With $F = 5$, $P = 0$, $S = 1$ the shapes go $32 \to 28 \to 14 \to 10 \to 5$: each conv takes off $F - 1 = 4$, each pool halves.)

### AlexNet (2012): deep CNNs at ImageNet scale

AlexNet showed that CNNs could scale to large color-image datasets with GPU training. Its input was approximately $227\times227\times3$. The first convolution used

$$96 \text{ filters of size } 11\times11, \quad S = 4,$$

producing approximately

$$55\times55\times96$$

— exactly the parameter-sharing example from §5.1.5. Key design/training ideas:

- ReLU instead of saturating sigmoid/tanh activations (the vanishing-gradient fix from §4.2.15);
- max pooling between convolutional stages;
- heavy data augmentation and dropout to control overfitting;
- GPU training;
- progressively smaller filters deeper in the network ($11\times11 \to 5\times5 \to 3\times3$).

### VGGNet (2014): go deeper using small $3\times3$ filters

VGG popularized a very regular architecture: repeated $3\times3$ convolutions with stride 1 and padding 1, followed periodically by $2\times2$ max pooling.

**Why stack small filters?** Two $3\times3$ convolutions have an effective receptive field similar to a $5\times5$ convolution, while adding an extra nonlinearity and often using fewer parameters. Three $3\times3$ convolutions similarly build approximately a $7\times7$ receptive field.

:::ex Receptive field and parameters, with $C$ channels in and out
Each extra $3\times3$ layer widens what one output neuron sees by 2 pixels: $n$ stacked layers see $(2n + 1)\times(2n + 1)$, so $n = 2 \Rightarrow 5\times5$, $n = 3 \Rightarrow 7\times7$.

Weights (ignoring biases), using $F^2D_1K$ with $D_1 = K = C$:

$$\text{two } 3\times3: \ 2\cdot9C^2 = 18C^2 \quad\text{vs}\quad \text{one } 5\times5: \ 25C^2,$$

$$\text{three } 3\times3: \ 3\cdot9C^2 = 27C^2 \quad\text{vs}\quad \text{one } 7\times7: \ 49C^2.$$

Same view of the image, fewer parameters, and two or three ReLUs instead of one.
:::

:::fig receptive-field
:::

:::cap
One layer-2 neuron reads a $3\times3$ block of layer-1 neurons, each of which reads a $3\times3$ input patch: together they cover $5\times5$.
:::

:::viz receptive | Add layers or dilation and watch how much of the input one output neuron depends on.
:::

:::add Intuition
VGG’s lesson is architectural simplicity: keep the local operation small and repeat it many times. Depth gradually grows the receptive field while inserting nonlinear transformations between stages (depth composes features, §4.2.16).
:::

### GoogLeNet / Inception (2014–2015): parallel receptive fields

Instead of forcing every layer to choose one filter size, Inception applies several operations in parallel and **concatenates** their outputs along the channel dimension. A simplified module contains branches such as

$$1\times1, \qquad 3\times3, \qquad 5\times5, \qquad \text{pooling.}$$

:::fig inception
:::

:::cap
Simplified Inception idea: process the same input at several spatial scales, then concatenate the resulting feature maps.
:::

The $1\times1$ convolutions are especially important as **channel bottlenecks**: they reduce channel depth before expensive larger convolutions and can also mix information across channels. (A $1\times1$ filter still spans the full depth, so at each pixel it is just a small FC layer across channels.) For all branches to concatenate, they must keep the same $H\times W$ — each uses “same” padding, $P = (F-1)/2$.

### ResNet (2015): learn a residual correction

Very deep plain networks can become harder to optimize even when they have more representational capacity. ResNet introduced the skip connection

$$\boxed{\mathbf y = \mathcal F(\mathbf x, W) + \mathbf x.}$$

Instead of asking a block to learn the full mapping $H(\mathbf x)$ directly, the residual branch learns the change

$$\mathcal F(\mathbf x) = H(\mathbf x) - \mathbf x.$$

If no change is needed, the block can simply learn $\mathcal F(\mathbf x)\approx0$ and pass $\mathbf x$ through.

:::fig resblock
:::

:::cap
Residual block: the learned branch adds a correction $\mathcal F(\mathbf x, W)$ to an identity shortcut.
:::

The skip path gives both activations and gradients a **direct route** through the network. If spatial size or channel count changes, a projection shortcut such as a $1\times1$ convolution can transform $\mathbf x$ so the shapes match before addition.

:::add Added note
**Why the gradient survives.** Differentiate the block:

$$\frac{\partial\mathbf y}{\partial\mathbf x} = \frac{\partial\mathcal F}{\partial\mathbf x} + I.$$

Even if the branch’s Jacobian is tiny, the $I$ passes the gradient back unchanged. In §4.2.15 the gradient was a **product** of many factors $<1$ and vanished; with shortcuts there is always a path whose factor is exactly 1.
:::

Bottleneck ResNet blocks often use

$$1\times1 \to 3\times3 \to 1\times1$$

to reduce channels, perform spatial processing, and restore channels efficiently.

:::ex Bottleneck savings (weights, biases ignored)
A plain $3\times3$ conv on 256 channels in and out: $9\cdot256\cdot256 = 589{,}824$.

Bottleneck $256 \xrightarrow{1\times1} 64 \xrightarrow{3\times3} 64 \xrightarrow{1\times1} 256$:

$$1\cdot256\cdot64 + 9\cdot64\cdot64 + 1\cdot64\cdot256 = 16{,}384 + 36{,}864 + 16{,}384 = 69{,}632,$$

about $8.5\times$ fewer. The expensive $3\times3$ only ever runs on 64 channels.
:::

### Architecture progression: what changed?

| Architecture | Main lesson to remember |
|---|---|
| **LeNet-5** | Local filters + sharing + pooling + FC classification form a workable end-to-end vision pipeline. |
| **AlexNet** | Deep CNNs scale with ReLU, GPUs, augmentation, dropout, and max pooling. |
| **VGG** | Repeated small $3\times3$ filters can build large receptive fields through depth. |
| **Inception** | Parallel branches capture multiple scales; $1\times1$ convs make channel mixing and bottlenecks efficient. |
| **ResNet** | Identity shortcuts make very deep optimization practical by learning residual corrections. |

## 5.1.14 One Final End-to-End Example

Consider a simple image classifier:

$$\begin{aligned} 32\times32\times3 &\to \text{CONV}(3, 1, 1, K = 32) \to \text{ReLU} \to \text{POOL}(2, 2)\\ &\to \text{CONV}(3, 1, 1, K = 64) \to \text{ReLU} \to \text{POOL}(2, 2)\\ &\to \text{Flatten} \to \text{FC}. \end{aligned}$$

(CONV$(F, S, P, K)$ and POOL$(F, S)$.) Track the shapes:

$$32\times32\times3 \to 32\times32\times32 \to 16\times16\times32 \to 16\times16\times64 \to 8\times8\times64.$$

Flattening gives

$$8\cdot8\cdot64 = 4096$$

features for the FC classifier.

Now track parameters in the convolutional layers. First convolution:

$$32(3\cdot3\cdot3 + 1) = 896.$$

Second convolution:

$$64(3\cdot3\cdot32 + 1) = 18{,}496.$$

Note the second layer’s filters are $3\times3\times32$: depth 32 because that’s how many maps the first layer produced. Pooling contributes no learnable parameters.

| Layer | Output shape | Parameters |
|---|---|---|
| Input | $32\times32\times3$ | 0 |
| CONV $3\times3$, $K = 32$, $P = 1$ | $32\times32\times32$ | $896$ |
| ReLU | $32\times32\times32$ | 0 |
| POOL $2\times2$, $S = 2$ | $16\times16\times32$ | 0 |
| CONV $3\times3$, $K = 64$, $P = 1$ | $16\times16\times64$ | $18{,}496$ |
| ReLU | $16\times16\times64$ | 0 |
| POOL $2\times2$, $S = 2$ | $8\times8\times64$ | 0 |
| Flatten | $4096$ | 0 |
| FC to 10 classes (e.g.) | $10$ | $4096\cdot10 + 10 = 40{,}970$ |

(The FC row assumes a 10-class head to show the count; it isn’t fixed by the example. Even this small head has twice as many parameters as both conv layers together.)

:::viz shapes | Pick one of the notes’ examples, then change $K$, $F$, $S$, $P$ of a conv layer: shapes and parameter counts update, and sizes that do not tile turn red.
:::

This example captures the entire CNN logic: spatial feature extraction with shared local filters, controlled downsampling, then classification using the learned feature representation.

## 5.1.15 Quick Reference

|{stack}
| Concept | Meaning / formula | Remember |
|---|---|---|
| **Input volume** | $W_1\times H_1\times D_1$ | keep it spatial |
| **Filter** | $F\times F\times D_1$; local spatially, full-depth | sees $F^2D_1$ inputs |
| **One activation-map cell** | local patch/filter dot product + bias | $\mathbf w^T\mathbf x + b$ on a patch |
| **Number of filters** | $K = D_2$ | one filter $\to$ one map |
| **Conv spatial size** | $W_2 = (W_1 - F + 2P)/S + 1$, same for height | must be an integer |
| **Same conv, $S = 1$** | $P = (F - 1)/2$ for odd $F$ | $F = 3 \Rightarrow P = 1$ |
| **Conv parameters** | $K(F^2D_1 + 1)$ | no $W_2, H_2$ in it |
| **Parameter sharing** | same filter weights reused at every spatial location | gradient sums over positions |
| **ReLU** | elementwise nonlinearity applied while data is still a volume | shape unchanged |
| **Dilation** | insert gaps between filter samples to enlarge receptive field | $F_{\text{eff}} = d(F-1) + 1$ |
| **Max / avg pool** | downsample each depth slice independently; no learned parameters | $W_2 = (W_1 - F)/S + 1$ |
| **Pooling depth** | unchanged: $D_2 = D_1$ |  |
| **Flatten** | convert final $H\times W\times C$ volume into a vector for an FC head | only once, at the end |
| **FC as conv** | FC on $7\times7\times512$ = 4096 filters of $7\times7\times512$ | output $1\times1\times4096$ |
| **Stacked $3\times3$** | $n$ layers see $(2n+1)\times(2n+1)$ | $18C^2 < 25C^2$ |
| **$1\times1$ conv** | per-pixel channel mixing / bottleneck | cuts depth cheaply |
| **Residual block** | $\mathbf y = \mathcal F(\mathbf x, W) + \mathbf x$ | gradient gets $+I$ |

:::def Keep this flow in mind
If you can answer these four questions for any CNN layer, you understand its mechanics:

1. What input patch does one output neuron see?
2. What filter parameters are reused across spatial positions?
3. What is the output shape after $F, S, P, K$?
4. How many *learned parameters* are there, versus how many *activations* are produced?
:::
