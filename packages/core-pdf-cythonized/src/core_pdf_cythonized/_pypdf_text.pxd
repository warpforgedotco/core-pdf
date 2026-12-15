# SPDX-License-Identifier: AGPL-3.0-only

cdef enum:
    # core's scanner keeps this many operands of an operator; more are left to it.
    OPERAND_CAPACITY = 16
    ITEM_CAPACITY = 1024

# What a token is.
cdef enum:
    NUMBER = 0
    LITERAL = 1  # A literal string with no escape, nesting or line end.
    ESCAPED = 2  # Any other literal string.
    HEX = 3
    NAME = 4
    ARRAY = 5
    DICTIONARY = 6

# An operator's characters, the first in the highest byte.
cdef enum:
    OP_QUOTE = 0x27
    OP_DOUBLE_QUOTE = 0x22
    OP_B = 0x42
    OP_F = 0x46
    OP_G = 0x47
    OP_J = 0x4A
    OP_K = 0x4B
    OP_M = 0x4D
    OP_Q = 0x51
    OP_S = 0x53
    OP_W = 0x57
    OP_b = 0x62
    OP_c = 0x63
    OP_d = 0x64
    OP_f = 0x66
    OP_g = 0x67
    OP_h = 0x68
    OP_i = 0x69
    OP_j = 0x6A
    OP_k = 0x6B
    OP_l = 0x6C
    OP_m = 0x6D
    OP_n = 0x6E
    OP_q = 0x71
    OP_s = 0x73
    OP_v = 0x76
    OP_w = 0x77
    OP_y = 0x79
    OP_B_STAR = 0x422A
    OP_BT = 0x4254
    OP_BX = 0x4258
    OP_CS = 0x4353
    OP_DP = 0x4450
    OP_ET = 0x4554
    OP_EX = 0x4558
    OP_MP = 0x4D50
    OP_RG = 0x5247
    OP_SC = 0x5343
    OP_T_STAR = 0x542A
    OP_TD = 0x5444
    OP_TJ = 0x544A
    OP_TL = 0x544C
    OP_Tc = 0x5463
    OP_Td = 0x5464
    OP_Tf = 0x5466
    OP_Tj = 0x546A
    OP_Tm = 0x546D
    OP_Tr = 0x5472
    OP_Ts = 0x5473
    OP_Tw = 0x5477
    OP_Tz = 0x547A
    OP_W_STAR = 0x572A
    OP_b_STAR = 0x622A
    OP_cm = 0x636D
    OP_cs = 0x6373
    OP_d0 = 0x6430
    OP_d1 = 0x6431
    OP_f_STAR = 0x662A
    OP_gs = 0x6773
    OP_re = 0x7265
    OP_rg = 0x7267
    OP_ri = 0x7269
    OP_sc = 0x7363
    OP_sh = 0x7368
    OP_BDC = 0x424443
    OP_BMC = 0x424D43
    OP_EMC = 0x454D43
    OP_SCN = 0x53434E
    OP_scn = 0x73636E
