"""Objects under 3D rotation (family: rot3d): ModelNet10 objects drawn at any rotation.

A picture is encoded once into a latent made of parts that turn with the object. A hypothesis
about the pose is a rotation applied to the latent by a fixed matrix; a head reads the turned
latent and a noise level and returns one energy per class. Recognition is a descent over the
rotation through landscapes from wide to narrow, and the class is read where it ends.
That is `rot3d.model: latent`; `vol` and `sim3` keep the descent but hold the latent as a grid of
voxels, and `flat` is the feed-forward baseline (see README.md in this folder).

    prep     ModelNet10 meshes -> one cloud of surface points per object (numpy only)
    views    rotations, the usual pose, pictures drawn from the clouds on the GPU
    model    the latent model and the feed-forward baseline on the same encoder; build() picks any model
    losses   what a training step asks of the latent model or the baseline (hands vol and sim3 on)
    eval     the descent and the test over tilts (hands Sim(3) runs on to sim3_eval)
    poses    the standard look at a run: where the descent leaves tilted views, by class
    train    optimize, checkpoint, resume, evaluate once at the end
    vol      model `vol`: a voxel latent turned by resampling, and its losses
    sim3     model `sim3`: the voxel latent under rotation, zoom and shift, its group operations and its descent
    sim3_losses   what a training step asks of the sim3 model, or of the baseline with zoom or shift
    sim3_eval     the test over tilt, zoom and shift, which the vlm and clip runs of the sim3d configs share
    vlm      a vision-language model asked on the same test (family: vlm)
    clip     CLIP on the same test (family: clip)

What is given. Labels only for views tilted by at most `label_tilt` degrees; poses (not labels)
up to `pose_tilt`; pairs of views of one object with the rotation between them.

Nothing is imported here: `python -m ebm.rot3d.prep` must run where torch cannot be loaded.
"""
