exp = dict(
    gpu=1,
    name='deeppruner_vkitti2_scene18_clone_frame296_id5_EQUALIZED',
    round=200,
    n_checkpoint=10,
    save_dir='/data3/luqi/yxing/stereo_PhysicalAttack/results/temporal/distance',
    log_level='info',
    log_grad_norm=True,
    equalize_frames=True,
    deterministic=False,   # cudnn.deterministic + torch.use_deterministic_algorithms
    strict_deterministic=False,  # strict mode: fail on unsupported ops, seed torch, TF32 off
    # --- read ONLY by src/opt_video_case_video.py (the D1 fork; all default OFF) ---
    # far_rounds: curriculum. 0 = off (train on deploy.train_frames only, historical). > 0:
    #   rounds 1..far_rounds train on deploy.train_frames; the remaining rounds train on the
    #   whole deployed window minus the holdout set (docs/scale_multiplex/02_D1_legal_envelope.md).
    far_rounds=0,
    # min_cell_board_px: physical-legality floor. > 0 asserts that the leaf cell is at least
    #   this many board pixels in BOTH dimensions (D1 uses 4.0: 3.1 cm at the reference frame).
    min_cell_board_px=0.0,
    # phase2_lr: learning rate after the curriculum switches to phase 2 (>0 switches once;
    #   0 = keep optimizer.lr). D1b far-protected arm uses 0.02 to stop the late oscillation.
    phase2_lr=0.0,
    # --- D3 options (read ONLY by src/opt_video_case_video.py; all default OFF) ---
    # lr_schedule: const | cosine; cosine decays optimizer.lr -> lr_final over exp.round.
    lr_schedule='const',
    lr_final=0.01,
    # coverage_weight > 0 enables coverage-aware per-frame gradient weights (equalised path):
    #   w_i = 1 + coverage_lambda * clip((tau_band - s_i)/tau_band, 0, 1), capped at coverage_wmax.
    coverage_weight=0.0,
    coverage_tau_far=0.30,
    coverage_tau_mid=0.50,
    coverage_tau_near=0.60,
    coverage_lambda=2.0,
    coverage_wmax=3.0,
    # dist_target=1 replaces the one-period target with s_target = c_band * (w/B):
    #   pred_target = gt * (1 - s_target); c values rise toward near (D3 plan).
    dist_target=0,
    dist_target_c_far=0.60,
    dist_target_c_mid=0.75,
    dist_target_c_near=1.00,
)

dataset = dict(
    name='vkitti2',
    root='/data3/luqi/yxing/dataset/Virtual_KITTI2',
    scene='18',
    variation='clone',
    # normalize=True, # normalize to [0,1] range
)

model = dict(
    name='deeppruner',
    ckpt='/data3/luqi/yxing/stereo_PhysicalAttack/src/model/_checkpoints/DeepPruner-best-kitti.tar',
    loss = dict(
        unit_norm=True,
        alpha=0.1,
        beta=10,
        gamma=10,
        delta=1.0,
        # hard {0,1} board on the forward pass with a straight-through gradient, so the
        # victim only ever sees a printable board. Set alpha=gamma=0 alongside it: entropy
        # has zero gradient on an already-binary board.
        binarize_ste=False,
        # --- read ONLY by src/opt_video_case_eot.py (the other scripts never look at it) ---
        # Target for the victim's disparity inside the patch. 0 = historical (disparity -> 0).
        # k > 0 asks for max(true disparity - k * u_px, 0): the prediction slides by k tile
        # widths instead of collapsing to zero. Must exist here for `--set` to coerce it to int.
        period_k=0,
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
    size=(128, 181), # user given patch (height, width) in pixel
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
    # --- read ONLY by src/opt_video_case_eot.py ---
    # leaf_size: optimize a grid COARSER than the unit, each value covering several board pixels,
    #   so the board cannot express detail the camera cannot resolve at the far end of the window
    #   (docs/bandwidth_cap_design.md). (0, 0) = off. Must divide unit_size, e.g. (16,18) or
    #   (8,9) for a (32,36) unit. Implemented as a single-level pyramid; mixture is off.
    leaf_size=(0, 0),
)

deploy = dict(
    start_frame_idx=296, # frame index starts from 0
    frame_mask_left='/data3/luqi/yxing/stereo_PhysicalAttack/assets/masks/scene18_frame296_som_id5_mask.jpg.png',
    # --- read ONLY by src/opt_video_case_eot.py ---
    # Random imaging perturbation, redrawn per frame, per view, every round (utils/eot.py).
    # eot_psf_range : (lo, hi) of the camera blur sigma in image pixels; (0.0, 0.0) = off
    # eot_shift_px  : half-width of the random sub-pixel shift in image pixels (<= 0.5); 0.0 = off
    # eot_seed      : seed of the sampler's own generator (never the global one)
    eot_psf_range=(0.0, 0.0),
    eot_shift_px=0.0,
    eot_seed=0,
    # Which frames give gradient, which are held out, and how the window is split for reporting
    # (docs/far_range_experiments/05_batch2_transfer_matrix.md). Frame NUMBERS of the clip, all
    # ranges inclusive, so a set is exactly what the design note says and not a re-derivation from
    # u_px. (0, 0...) = off = the historical behaviour: every frame of the window gives gradient.
    #   train_frames   (first, last): only window frames in this range give gradient
    #   holdout_frames (a0, a1, b0, b1): two blocks scored every checkpoint but never given gradient
    #   set_cuts       (far_last, mid_last): far = frames <= far_last, mid = up to mid_last, near = rest
    # Every window frame is still scored at each checkpoint; effect.csv labels each row with
    # `split` (0 = trained, 1 = held out, 2 = in the window but untrained).
    train_frames=(0, 0),
    holdout_frames=(0, 0, 0, 0),
    set_cuts=(0, 0),
    # --- renderer capabilities added for the E1-E3 probes and the E4 fork (all default OFF) ---
    # Read by experiments/probes/* and (later) src/opt_video_case_phys.py; never by
    # opt_video_case_origin.py / opt_video_case_multiscale.py. Defaults reproduce the
    # historical render exactly, so no archived run and no rerun of the single-scale baseline
    # changes. They must live here for --set to coerce them (CLAUDE.md "Configuration": a key
    # missing from the config is silently stored as a string by apply_cli_overrides).
    #   patch_scale     physical-size multiplier of the printed board (1.0 = historical
    #                   convention "1 patch px = 1 image px at the reference frame")
    #   area_samples    k*k midpoint supersampling of the destination-pixel footprint (area
    #                   integration; 1 = historical point sampling)
    #   psf_sigma       screen-space sensor PSF sigma in frame pixels (0 = off)
    #   quant_levels    printable tones incl. both extremes applied in board space (0/1 = off)
    #   gain_range      (lo, hi) uniform illumination gain drawn per evaluation draw (1,1 = off)
    #   offset_range    (lo, hi) uniform illumination offset per draw (0,0 = off)
    #   render_frames_only  E4 fork: render only the frames that take gradient this round
    #   phase2_frames  (first, last) D1 fork: gradient frames of curriculum phase 2 (the whole
    #                  deployed window when (0,0)); e.g. (286,306) trains mid/near only so the
    #                  far band cannot be forgotten during the all-frame phase
    phase2_frames=(0, 0),
    patch_scale=1.0,
    area_samples=1,
    psf_sigma=0.0,
    quant_levels=0,
    gain_range=(1.0, 1.0),
    offset_range=(0.0, 0.0),
    render_frames_only=False,
)