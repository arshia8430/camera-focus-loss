# Focus geometry for camera losses

The project asks whether comparing the 3D geometry produced by two cameras gives better supervision for position, rotation, and focal length. The four points are virtual landmarks constructed from the camera itself. The prediction and target each produce four points, and the loss compares the four corresponding pairs. The intended application is frame-by-frame supervision for camera motion generation. The repository currently benchmarks direct camera optimization against a known target.

The Persian write-up derives Hard and Soft and gives the proposed frame-wise loss. The slide deck starts with the difficulties of rotation representations, then moves to focal length, translation, and the geometry of the viewing frustum. Slides 16–22 explain the construction and slides 23–31 motivate and derive Soft. The 5D, 6D, and 9D rotation representations in the early slides provide background. The experiments use an axis-angle update or a look-at parameterization to optimize a camera with a valid rotation matrix. [Persian write-up](Focus_Geometry_Loss_Rewritten_FA.docx) · [Research presentation](DMLPresentation10_Dehghanian.pptx) · [Experiment guide](EXPERIMENTS.md)

## From a pixel to a world-space point

The code stores a batch of cameras as `K` and `R` with shape `(B, 3, 3)` and `t` with shape `(B, 3)`. Here `R` is camera-to-world and `t` is the world-space camera center. The camera axes are right, down, and forward. For a world-to-camera transform with rotation $R_{wc}$ and offset $t_{wc}$, the equivalent camera-to-world rotation is $R_{wc}^{T}$ and the center is $-R_{wc}^{T}t_{wc}$. The renderers make the inverse conversion before calling PyTorch3D. [Camera utilities](../utils.py) · [HSSD renderer](../scene.py) · [Procedural renderer](../synth_scene.py)

1. Choose the top-left, top-right, bottom-right, and bottom-left pixel centers. For the default 224 × 224 image these are `(0,0)`, `(223,0)`, `(223,223)`, and `(0,223)`.
2. Turn a homogeneous pixel $p_i=(u_i,v_i,1)^T$ into a camera-space ray $q_i=K^{-1}p_i$. Its third component equals 1.
3. At axial depth $z_f$, the point on the ray is $z_fq_i$. Rotate it and add the camera center to obtain $F_i=t+z_fRq_i$. Compute the unit world direction $d_i=Rq_i/\lVert q_i\rVert$ for Soft.

The plane at $z_f$ is attached to each camera. Its depth is measured along that camera’s forward axis. The distance traveled along a particular ray is $z_f\lVert q_i\rVert$. For example, with $R=I$, $t=0$, $f_x=f_y=112$, $(c_x,c_y)=(112,112)$, and $z_f=1$, the top-left corner gives $F=(-1,-1,1)$. Doubling the focal length gives $F=(-0.5,-0.5,1)$, which moves the corner toward the optical axis. Changing camera position shifts the rectangle and changing orientation rotates it about the camera center.

The project uses “focus” to name this reference geometry. $z_f$ is a chosen distance in scene units. The document derives the method with $z_f=1$. The code sweeps several values. The pinhole helper can read separate $f_x,f_y,c_x,c_y$ from a zero-skew intrinsic matrix. The experiments construct one shared focal length and a fixed principal point at `IMG / 2` for both axes. Lens distortion is outside this model. [Loss definitions](../losses.py) · [Camera utilities](../utils.py) · [Configuration](../config.py)

## What the losses measure

| Loss | How it compares cameras |
| --- | --- |
| Hard | Mean squared difference of the four world-space corners over all 12 coordinates, $L_H=\frac{1}{12}\sum_i\lVert F_i-F_i^\star\rVert^2$. |
| Dir-only | Mean squared difference of four unit ray directions, $L_{dir}=\frac{1}{12}\sum_i\lVert d_i-d_i^\star\rVert^2$. Translation has zero influence on this loss. |
| Soft | $L_H+\frac{\sigma^2}{2}L_{dir}$. This still uses the four corner rays. |
| SoftGrid | A Gaussian-weighted average of Soft over a default 5 × 5 pixel neighborhood per corner, for 100 ray samples in total. The width $\rho$ is in pixels and the default grid includes extrapolated rays outside the image. |
| SoftSqrt / SoftGridSqrt | Square-root forms with a small numerical offset. They preserve the corresponding loss’s ranking in exact arithmetic and rescale its gradients during optimization. |
| Hard-Z / Soft-Z | Variants in `exp6.py` that set $z_f$ using an approximate target-view scene depth. |

For Soft, write each path as $F_i+s d_i$, with $s$ the signed distance from that camera’s focus point. Multiplying both paths by $g(s)=\exp(-s^2/(2\sigma^2))$ and squaring their difference yields the effective weight $g(s)^2$. After division by $\int g(s)^2 ds=\sqrt{\pi}\sigma$, the weight has mean zero and second moment $\sigma^2/2$. Expanding the squared distance gives a point term, a term linear in $s$ that integrates to zero, and the direction term. The derivation integrates along the full line, including positions behind the camera when $s$ is sufficiently negative. The production implementation evaluates the closed form. `loss_soft_numeric` is a quadrature reference used by the sanity checks. [Loss definitions](../losses.py) · [Sanity checks](../sanity_checks.py)

The reference depth controls the strength of the orientation and focal effects relative to translation. With a pure position error $\Delta t$, Hard and Soft both equal $\lVert\Delta t\rVert^2/3$. With only a focal error at a fixed orientation and position, the Hard value grows as $z_f^2$ for the same pair of focal lengths. The Soft direction weight grows as $\sigma^2$, which explains why a large $\sigma$ can produce rankings close to Dir-only. Matching the length units of $t$, $z_f$, and $\sigma$ preserves their relative influence when scene units change.

## What four points tell us

The four labeled corners form a rectangle. Its edges give the camera’s right and down axes and encode focal length through their lengths. Their cross product gives the forward axis. With positive focal length, known principal point, and fixed positive $z_f$, those quantities also determine the camera center. Thus exact equality of all four corners identifies the camera in the restricted pinhole model used by the experiments. The slide 23 diagram shows the ambiguity of **one** matched point. In the full Hard loss, all four pairs must match for the loss to be zero.

The fourth rectangle corner is determined by the other three, since $F_1+F_3=F_2+F_4$. Its inclusion gives a symmetric penalty over the image. In fact $F(u,v)$ is affine in the pixel coordinates. For the squared Hard loss, a weighted pixel set with the same first and second moments gives the same objective. Soft adds unit ray directions, which are nonlinear in pixel coordinates. Whether corners give better gradients or better view alignment than other pixel layouts remains an empirical question.

If the principal point is free, Hard has an exact ambiguity. For example, increasing $c_x$ by $\delta$ and moving the camera center by $(z_f\delta/f_x)Re_x$ cancels the change in **every** plane point. The direction term can see that change. Even in the fixed-principal-point model, a smaller loss can mean a different trade-off between pose components and can disagree with visual similarity when scene depth or occlusion changes.

## How it would supervise a model

For predicted and target camera sequences, compute the chosen loss on each pair of corresponding frames and average the frame losses. This supplies per-frame supervision from the target camera parameters. Smooth camera velocity, acceleration, and shot behavior would require separate evidence and, if needed, a temporal objective. The repository’s optimization trajectories show successive attempts to recover one target camera. The existing figures measure those attempts, so they cannot establish sequence-model training quality. [Shared optimizer](../optim.py) · [Similarity trajectories](../exp3_similarity_trajectory.py) · [Persian write-up](Focus_Geometry_Loss_Rewritten_FA.docx)
