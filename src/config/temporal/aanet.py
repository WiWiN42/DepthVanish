exp = dict(
    gpu=0,
    name='aanet_vkitti2_scene18_clone_frame296_id5_EQUALIZED',
    round=200,
    n_checkpoint=10,
    save_dir='/data3/luqi/yxing/stereo_PhysicalAttack/results/temporal/distance',
    log_level='info',
    log_grad_norm=True,
    equalize_frames=True,
    deterministic=False,   # cudnn.deterministic + torch.use_deterministic_algorithms
)

dataset = dict(
    name='vkitti2',
    root='/data3/luqi/yxing/dataset/Virtual_KITTI2',
    scene='18',
    variation='clone',
    # normalize=True, # normalize to [0,1] range
)

model = dict(
    name='aanet',
    ckpt='/data3/luqi/yxing/stereo_PhysicalAttack/src/model/_checkpoints/aanet_kitti15-fb2a0d23.pth',
    loss = dict(
        unit_norm=True,
        alpha=0.1,   # entropy weight: 0.1 -> 0.5, push harder toward binary (0/1)
        beta=0.01,
        gamma=10,     # TV weight: 10 -> 3, stop suppressing texture formation
        delta=1,
        # hard {0,1} board on the forward pass with a straight-through gradient, so the
        # victim only ever sees a printable board. Set alpha=gamma=0 alongside it: entropy
        # has zero gradient on an already-binary board.
        binarize_ste=False,
    )
)

optimizer = dict(
    lr=0.1
)



# # FOR VERIFICATION ONLY
# patch = dict(
#     file='/home/yxing/projects/stereo_PhysicalAttack/assets/patches/aanet.jpg',
#     mode='maximum_size', # 'given_size' or 'maximum_size'
#     given_width=40, # will not be used if mode is 'maximum_size'
#     given_height=40, # will not be used if mode is 'maximum_size'
# )

patch = dict(
    mode='given_size', # 'given_size' or 'fit_size'
    # size=(32, 36), # minimal to place a single unit
    # size=(256, 362), # x0.4
    # size=(256, 362), # x0.8
    size=(128, 181), # user given patch (height, width) in pixel
    # size=(256, 362), # x1.2
    # size=(256, 362), # x1.4
    # size=(256, 362), # x1.8
    # size=(256, 362), # x2.0
    colored=False,
    # yx_tiles=(4,5),
    unit_size=(32,36), # (height, width)
    # --- options below are read ONLY by src/opt_video_case_multiscale.py ---
    # opt_video_case_origin.py never looks at them, so adding them here leaves every existing
    # result and every rerun of the original script bit-identical. The defaults are all the
    # historical behaviour; a run only changes when one is deliberately set.
    #
    # n_levels: 0 keeps the single optimized tensor. N > 0 optimizes a pyramid of N textures
    #   plus a per-pixel softmax mixture over them, so the coarse/fine balance is learned
    #   rather than hand-set. Levels are DERIVED from unit_size by repeated halving, so a
    #   unit_size sweep carries its pyramid with it: (32,36) with n_levels=4 gives
    #   [(4,5), (8,9), (16,18), (32,36)].
    n_levels=0,
    levels=None,        # explicit [(h,w), ...]; wins over n_levels when set
    mix_temp=1.0,       # softmax temperature on the mixture; lower is more winner-take-all
    learn_mix=True,     # False freezes the blend at uniform 1/L -- the control arm
    # init_noise: std of seeded Gaussian noise on the texture leaves, expressed in units of
    #   the ASSEMBLED unit so it means the same thing with or without a pyramid. 0.0 is the
    #   historical all-zeros init. Non-zero matters mainly for binarize_ste: at exactly 0.5
    #   every pixel sits on the threshold and sign(0)=+1 makes round 1 a uniformly white tile.
    init_noise=0.0,
    init_seed=0,
)

deploy = dict(
    start_frame_idx=296, # frame index starts from 0
    frame_mask_left='/data3/luqi/yxing/stereo_PhysicalAttack/assets/masks/scene18_frame296_som_id5_mask.jpg.png',
)