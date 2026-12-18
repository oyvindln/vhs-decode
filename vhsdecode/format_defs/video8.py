"""Module containing parameters for video8 and hi8"""


def fill_rfparams_8mm_shared(rfparams):
    # Upper frequency of bandpass to filter out chroma from the rf signal.
    # For vhs decks it's typically a bit more than 2x cc
    rfparams["chroma_bpf_upper"] = 1150000
    rfparams["chroma_bpf_order"] = 10

    rfparams["fm_audio_channel_0_freq"] = 1500000
    rfparams["fm_audio_channel_1_freq"] = 1700000
    rfparams["chroma_bpf_lower"] = 180000
    rfparams["chroma_audio_notch_freq"] = rfparams["fm_audio_channel_0_freq"]


def fill_rfparams_video8_shared(rfparams):
    """Fill in parameters that are shared between systems for VHS"""

    fill_rfparams_8mm_shared(rfparams)

    # sync 4.2 mhz
    # peak white 5.4 mhz

    # ch1 is 1/2 fh higher than ch2

    # PAL and NTSC uses the same main de-emphasis
    # Temporary video emphasis filter constants
    # Ideally we would calculate this based on tau and 'x' value
    # video8 uses same time constant as vhs, but lower 'x' value

    # TODO: LP mode uses different main deemph
    rfparams["deemph_mid"] = 273755.82
    # rfparams["deemph_gain"] = 13.9794
    rfparams["deemph_gain"] = 11.5794
    rfparams["deemph_q"] = 0.4613901

    # Parameters for high-pass filter used for non-linear deemphasis, these are
    # probably not correct.
    # 198943.67
    rfparams["nonlinear_highpass_freq"] = 265000
    rfparams["nonlinear_exp_scaling"] = 0.43 # 0.53
    rfparams["nonlinear_scaling_1"] = 0.25 # 0.35
    # rfparams["nonlinear_scaling_2"] = 0.65
    rfparams["nonlinear_highpass_limit_h"] = 5000
    rfparams["nonlinear_highpass_limit_l"] = -20000
    rfparams["use_sub_deemphasis"] = True

    # Band-pass filter for Video rf.
    # TODO: Needs tweaking
    rfparams["video_bpf_low"] = 20000
    rfparams["video_bpf_high"] = 7000000
    # Band-pass filter order.
    # Order may be fine as is.
    rfparams["video_bpf_order"] = None
    # Sharper upper cutoff to get rid of high-frequency junk.
    rfparams["video_lpf_extra"] = 7150000
    rfparams["video_lpf_extra_order"] = 17

    ## TODO: Maybe a Notch filter for audio freqs
    rfparams["video_hpf_extra"] = 1900000
    rfparams["video_hpf_extra_order"] = 17

    # Low-pass filter on Y after demodulation
    rfparams["video_lpf_freq"] = 3500000
    rfparams["video_lpf_order"] = 6

    # Video Y FM de-emphasis (1.25~1.35µs)
    rfparams["deemph_tau"] = 1.30e-6

    rfparams["boost_rf_linear_0"] = 0.25
    rfparams["boost_rf_linear_20"] = 1
    rfparams["boost_rf_linear_double"] = False
    rfparams["start_rf_linear"] = 0

    rfparams["video_rf_peak_freq"] = 4.800000
    rfparams["video_rf_peak_gain"] = 2
    rfparams["video_rf_peak_bandwidth"] = 1.2e7

    # Filter to pull out high frequencies for high frequency boost
    # This should cover the area around reference white.
    # Used to reduce streaks due to amplitude loss on phase change around
    # sharp transitions.
    rfparams["boost_bpf_low"] = 4900000
    rfparams["boost_bpf_high"] = 5800000
    # Multiplier for the boosted signal to add in.
    rfparams["boost_bpf_mult"] = None


def fill_rfparams_hi8_shared(rfparams: dict, tape_speed: int):
    """Fill in parameters that are shared between systems for VHS"""

    fill_rfparams_8mm_shared(rfparams)

    # sync 5.7 mhz
    # peak white 7.7 mhz

    # white clip 220% - 10.1mhz?
    # dark clip 90%

    # no half-shift?

    # PAL and NTSC uses the same main de-emphasis
    # Temporary video emphasis filter constants
    # Ideally we would calculate this based on tau and 'x' value, for now
    # it's eyeballed based on graph and output.
    rfparams["deemph_mid"] = (
        760000  # 615000  # TODO: Not correct, needs to be fixed properly
    )
    rfparams["deemph_gain"] = 11.5794
    rfparams["deemph_q"] = 0.5#0.4613901

    # Parameters for high-pass filter used for non-linear deemphasis, these are
    # probably not correct.
    # 198943.67
    rfparams["nonlinear_highpass_freq"] = 260000
    rfparams["nonlinear_exp_scaling"] = 0.43
    rfparams["nonlinear_scaling_1"] = 0.25  # 0.45

    rfparams["use_sub_deemphasis"] = True

    # Band-pass filter for Video rf.
    # TODO: Needs tweaking
    rfparams["video_bpf_low"] = 1120000
    rfparams["video_bpf_high"] = 18210000
    rfparams["video_bpf_supergauss"] = False
    # Band-pass filter order.
    # Order may be fine as is.
    rfparams["video_bpf_order"] = None
    # Sharper upper cutoff to get rid of high-frequency junk.
    # Put some lower values for LP and non-existent EP mode atm for iffy samples
    rfparams["video_lpf_extra"] = [10310000, 9510000, 9510000][tape_speed]
    rfparams["video_lpf_extra_order"] = 16

    rfparams["video_hpf_extra"] = 1850000
    rfparams["video_hpf_extra_order"] = 16

    # Low-pass filter on Y after demodulation
    rfparams["video_lpf_freq"] = 5000000
    rfparams["video_lpf_order"] = 6

    # Video Y FM de-emphasis
    rfparams["deemph_tau"] = 0.47e-6  # From spec

    # Filter to pull out high frequencies for high frequency boost
    # This should cover the area around reference white.
    # Used to reduce streaks due to amplitude loss on phase change around
    # sharp transitions.
    rfparams["boost_bpf_low"] = 7200000
    rfparams["boost_bpf_high"] = 7800000
    # Multiplier for the boosted signal to add in.
    rfparams["boost_bpf_mult"] = 0

    rfparams["video_rf_peak_freq"] = 6.700000
    rfparams["video_rf_peak_gain"] = 2
    rfparams["video_rf_peak_bandwidth"] = 2.0e7

    # Use linear ramp to boost RF
    rfparams["boost_rf_linear_0"] = 0.25
    rfparams["boost_rf_linear_20"] = 1

    # Video EQ after FM demod (PAL VHS)
    rfparams["video_eq"] = {
        "loband": {"corner": 2.62e6, "transition": 500e3, "order_limit": 20, "gain": 2},
    }


def fill_chroma_params_pal(rfparams):
    # PAL color under carrier is 46.875 fH
    rfparams["color_under_carrier"] = (625 * 25) * 46.875
    # Phase rotation applied (in 90 degree / Pi/2 radian steps) to chroma signal on each hsync for each track.
    rfparams["chroma_rotation"] = [0, -1]


def fill_chroma_params_ntsc(rfparams):
    # NTSC color under carrier is 47.25 fH
    rfparams["color_under_carrier"] = (525 * (30 / 1.001)) * 47.25
    # Phase rotation applied (in 90 degree / Pi/2 radian steps) to chroma signal on each hsync for each track.
    rfparams["chroma_rotation"] = [0, 2]


def fill_sysparams_video8_shared(sysparams):
    # frequency/ire IRE change pr frequency (Is this labeled correctly?)
    sysparams["hz_ire"] = 1.2e6 / (100 + (-sysparams["vsync_ire"]))

    # 0 IRE level after demodulation
    sysparams["ire0"] = 5.4e6 - (sysparams["hz_ire"] * 100)


def fill_sysparams_hi8_shared(sysparams):
    # frequency/ire IRE change pr frequency (Is this labeled correctly?)
    sysparams["hz_ire"] = 2e6 / (100 + (-sysparams["vsync_ire"]))

    # 0 IRE level after demodulation
    sysparams["ire0"] = 7.7e6 - (sysparams["hz_ire"] * 100)


def get_rfparams_pal_video8(rfparams_pal):
    """Get RF params for PAL video8"""

    rfparams = {**rfparams_pal}

    # Video EQ after FM demod (PAL VHS)
    rfparams["video_eq"] = {
        "loband": {"corner": 2.62e6, "transition": 500e3, "order_limit": 20, "gain": 2},
    }

    fill_chroma_params_pal(rfparams)
    fill_rfparams_video8_shared(rfparams)

    return rfparams


def get_sysparams_pal_video8(sysparams_pal):
    sysparams = {**sysparams_pal}

    fill_sysparams_video8_shared(sysparams)

    # Mean absolute value of color burst for Automatic Chroma Control.
    # The value is eyeballed to give ok chroma level as of now, needs to be tweaked.
    # The burst is measured after the chroma deemphasis, which boosts it by around 1.2.
    sysparams["burst_abs_ref"] = 11000

    # sysparams["track_ire0_offset"] = [0, -7812.5]

    return sysparams


def get_rfparams_ntsc_video8(rfparams_ntsc):
    """Get RF params for PAL video8"""

    rfparams = {**rfparams_ntsc}

    fill_chroma_params_ntsc(rfparams)

    # Video EQ after FM demod (PAL VHS)
    rfparams["video_eq"] = {
        "loband": {"corner": 2.62e6, "transition": 500e3, "order_limit": 20, "gain": 2},
    }

    fill_rfparams_video8_shared(rfparams)

    return rfparams


def get_sysparams_ntsc_video8(sysparams_ntsc):
    sysparams = {**sysparams_ntsc}

    fill_sysparams_video8_shared(sysparams)

    # Mean absolute value of color burst for Automatic Chroma Control.
    # The value is eyeballed to give ok chroma level as of now, needs to be tweaked.
    # The burst is measured after the chroma deemphasis, which boosts it by around 1.2.
    sysparams["burst_abs_ref"] = 4900

    # sysparams["track_ire0_offset"] = [0, -7867]

    return sysparams


def get_rfparams_pal_hi8(rfparams_pal: dict, tape_speed: int):
    rfparams = {**rfparams_pal}

    fill_chroma_params_pal(rfparams)
    fill_rfparams_hi8_shared(rfparams, tape_speed)

    return rfparams


def get_sysparams_pal_hi8(sysparams_pal):
    sysparams = {**sysparams_pal}

    fill_sysparams_hi8_shared(sysparams)

    # Mean absolute value of color burst for Automatic Chroma Control.
    # The value is eyeballed to give ok chroma level as of now, needs to be tweaked.
    # The burst is measured after the chroma deemphasis, which boosts it by around 1.2.
    sysparams["burst_abs_ref"] = 11000

    return sysparams


def get_rfparams_ntsc_hi8(rfparams_ntsc: dict, tape_speed: int):
    """Get RF params for NTSC video8"""

    rfparams = {**rfparams_ntsc}

    fill_chroma_params_ntsc(rfparams)

    fill_rfparams_hi8_shared(rfparams, tape_speed)

    return rfparams


def get_sysparams_ntsc_hi8(sysparams_ntsc):
    sysparams = {**sysparams_ntsc}

    fill_sysparams_hi8_shared(sysparams)

    # Mean absolute value of color burst for Automatic Chroma Control.
    # The value is eyeballed to give ok chroma level as of now, needs to be tweaked.
    # The burst is measured after the chroma deemphasis, which boosts it by around 1.2.
    sysparams["burst_abs_ref"] = 4900

    return sysparams
