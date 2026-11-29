"""Objects under 3D rotation (family: rot3d): ModelNet10 objects drawn at any rotation.

A picture is encoded once into a latent made of parts that turn with the object. A hypothesis
about the pose is a rotation applied to the latent by a fixed matrix; a head reads the turned
latent and a noise level and returns one energy per class. Recognition is a descent over the
rotation through landscapes from wide to narrow, and the class is read where it ends.

    prep     ModelNet10 meshes -> one cloud of surface points per object (numpy only)
    views    rotations, the usual pose, pictures drawn from the clouds on the GPU
    model    the latent model and the feed-forward baseline on the same encoder
    losses   what a training step asks of either
    eval     the descent and the test over tilts
    poses    the standard look at a run: where the descent leaves tilted views, by class
    train    optimize, checkpoint, resume, evaluate once at the end

What is given. Labels only for views tilted by at most `label_tilt` degrees; poses (not labels)
up to `pose_tilt`; pairs of views of one object with the rotation between them.

Nothing is imported here: `python -m ebm.rot3d.prep` must run where torch cannot be loaded.
"""
