"""Auto-generated certified Odoo rules exported by CPRN (INV-24). Zero neural weights."""


def odoo_volume_discount(features: list[float]) -> float:
    """Certified CPRN rule (domain=[-1.0, 1.0]^6, formal bound <= 0.05016)."""
    for v in features:
        if v < -1.0 or v > 1.0:
            raise ValueError("Input outside certified Odoo contract domain D=[-1, 1]^6")
    total = 0.009140
    total += 0.117249 * max(0.0, -0.092224 + (-0.154724 * features[0]) + (0.291595 * features[1]) + (-0.377884 * features[2]) + (0.086288 * features[3]) + (-0.050583 * features[4]))
    total += 0.395264 * max(0.0, -0.170044 + (1.198570 * features[1]) + (0.018875 * features[2]))
    total += 0.353027 * max(0.0, -0.013046 + (0.651608 * features[0]))
    total += -0.060150 * max(0.0, 0.102112 + (-0.121593 * features[0]) + (-0.227094 * features[2]) + (-0.001788 * features[3]) + (-0.146627 * features[4]) + (0.016093 * features[5]))
    total += 0.536133 * max(0.0, -0.095337 + (1.139465 * features[0]) + (0.008972 * features[1]))
    return total

def odoo_vip_tier_rebate(features: list[float]) -> float:
    """Certified CPRN rule (domain=[-1.0, 1.0]^6, formal bound <= 0.05679)."""
    for v in features:
        if v < -1.0 or v > 1.0:
            raise ValueError("Input outside certified Odoo contract domain D=[-1, 1]^6")
    total = 0.203491
    total += -0.041199 * max(0.0, -0.314453 + (-0.012993 * features[0]) + (0.006496 * features[1]) + (-0.227375 * features[3]) + (0.097446 * features[4]) + (-0.825047 * features[5]))
    total += -0.402344 * max(0.0, 0.528320 + (-0.605099 * features[0]) + (-0.004765 * features[1]) + (-0.019058 * features[3]) + (0.019058 * features[5]))
    total += 0.112732 * max(0.0, 0.261719 + (0.456610 * features[0]) + (-0.003595 * features[1]) + (0.438633 * features[2]) + (-0.269651 * features[3]) + (-0.003595 * features[4]))
    total += -0.071472 * max(0.0, -0.323242 + (-0.236717 * features[0]) + (-0.097775 * features[4]) + (-0.653545 * features[5]))
    total += 0.714844 * max(0.0, 0.141602 + (1.431114 * features[2]) + (0.011269 * features[3]))
    return total

def odoo_late_payment_risk(features: list[float]) -> float:
    """Certified CPRN rule (domain=[-1.0, 1.0]^6, formal bound <= 0.06272)."""
    for v in features:
        if v < -1.0 or v > 1.0:
            raise ValueError("Input outside certified Odoo contract domain D=[-1, 1]^6")
    total = 0.053162
    total += -0.226196 * max(0.0, -0.304443 + (-1.039665 * features[0]) + (-0.196472 * features[1]) + (0.368385 * features[2]) + (-0.180099 * features[3]) + (0.286522 * features[5]))
    total += -0.389404 * max(0.0, -0.301270 + (-0.045103 * features[1]) + (-0.336946 * features[2]) + (0.167147 * features[3]) + (-0.098166 * features[4]) + (0.262659 * features[5]))
    total += 0.414551 * max(0.0, -0.014595 + (0.099609 * features[0]) + (-0.074707 * features[2]) + (1.581299 * features[3]))
    total += 0.189941 * max(0.0, 0.188599 + (0.004475 * features[0]) + (-0.143188 * features[1]) + (-0.134239 * features[2]) + (0.259529 * features[3]) + (-0.134239 * features[4]) + (0.568279 * features[5]))
    total += -0.303711 * max(0.0, 0.089966 + (0.450714 * features[0]) + (-0.033386 * features[1]) + (1.060013 * features[2]) + (0.233704 * features[5]))
    total += 0.438232 * max(0.0, -0.004696 + (-0.039429 * features[2]) + (1.251862 * features[3]))
    total += 0.321777 * max(0.0, 0.043365 + (-0.098991 * features[0]) + (-0.838127 * features[2]) + (-0.072594 * features[5]))
    return total

def odoo_reorder_urgency(features: list[float]) -> float:
    """Certified CPRN rule (domain=[-1.0, 1.0]^6, formal bound <= 0.03397)."""
    for v in features:
        if v < -1.0 or v > 1.0:
            raise ValueError("Input outside certified Odoo contract domain D=[-1, 1]^6")
    total = 0.065430
    total += 0.731934 * max(0.0, 0.280518 + (0.021408 * features[0]) + (-1.359413 * features[4]))
    total += 0.157349 * max(0.0, 0.076660 + (-1.085205 * features[0]) + (-0.230713 * features[1]) + (-0.375977 * features[4]) + (0.213623 * features[5]))
    total += 0.215210 * max(0.0, -0.078369 + (0.015175 * features[1]) + (0.015175 * features[2]) + (0.106224 * features[4]) + (0.642403 * features[5]))
    total += -0.131836 * max(0.0, 0.199951 + (0.001232 * features[0]) + (-0.000616 * features[1]) + (0.045589 * features[2]) + (0.019714 * features[3]) + (0.047438 * features[4]) + (-0.078241 * features[5]))
    total += -0.166138 * max(0.0, -0.023712 + (-0.206733 * features[0]) + (-0.228305 * features[1]))
    total += 0.452637 * max(0.0, 0.051636 + (-0.099953 * features[4]) + (1.153999 * features[5]))
    total += -0.116333 * max(0.0, 0.000068 + (-1.095863 * features[0]) + (0.276123 * features[5]))
    total += 0.225952 * max(0.0, -0.029373 + (0.071243 * features[0]) + (-0.646278 * features[4]) + (-0.020355 * features[5]))
    return total

def odoo_shipping_surcharge(features: list[float]) -> float:
    """Certified CPRN rule (domain=[-1.0, 1.0]^6, formal bound <= 0.03273)."""
    for v in features:
        if v < -1.0 or v > 1.0:
            raise ValueError("Input outside certified Odoo contract domain D=[-1, 1]^6")
    total = 0.004158
    total += 0.439941 * max(0.0, -0.078857 + (-0.679695 * features[0]) + (0.216606 * features[1]) + (0.948586 * features[5]))
    total += 0.562012 * max(0.0, -0.117981 + (-0.424187 * features[1]) + (0.739861 * features[2]) + (0.029594 * features[3]) + (-1.252831 * features[4]) + (-0.009865 * features[5]))
    total += -0.566406 * max(0.0, -0.042236 + (-0.492104 * features[0]) + (0.060352 * features[1]) + (-0.004642 * features[3]) + (0.589596 * features[5]))
    total += 0.804688 * max(0.0, -0.148804 + (0.026794 * features[0]) + (0.850723 * features[1]) + (-0.006699 * features[2]) + (0.006699 * features[4]) + (0.797134 * features[5]))
    total += 0.195312 * max(0.0, 0.009506 + (0.019672 * features[0]) + (0.098362 * features[1]) + (0.153008 * features[2]) + (-0.137707 * features[4]) + (0.277599 * features[5]))
    total += -0.851562 * max(0.0, -0.070374 + (-0.276215 * features[1]) + (0.506393 * features[2]) + (0.013153 * features[3]) + (-0.835220 * features[4]) + (0.013153 * features[5]))
    return total

def odoo_margin_floor_guard(features: list[float]) -> float:
    """Certified CPRN rule (domain=[-1.0, 1.0]^6, formal bound <= 0.04166)."""
    for v in features:
        if v < -1.0 or v > 1.0:
            raise ValueError("Input outside certified Odoo contract domain D=[-1, 1]^6")
    total = 0.001220
    total += -0.048645 * max(0.0, 0.191040 + (0.148539 * features[0]) + (0.337852 * features[1]) + (0.369890 * features[3]) + (0.002913 * features[4]))
    total += 0.947266 * max(0.0, 0.005314 + (1.030945 * features[0]) + (-0.511414 * features[1]))
    total += 0.320312 * max(0.0, -0.388428 + (0.546963 * features[3]))
    return total

def odoo_credit_limit_score(features: list[float]) -> float:
    """Certified CPRN rule (domain=[-1.0, 1.0]^6, formal bound <= 0.04244)."""
    for v in features:
        if v < -1.0 or v > 1.0:
            raise ValueError("Input outside certified Odoo contract domain D=[-1, 1]^6")
    total = -0.103088
    total += 0.162476 * max(0.0, 0.291016 + (0.124871 * features[2]))
    total += -0.176147 * max(0.0, -0.108032 + (-0.445709 * features[4]))
    total += -0.482422 * max(0.0, -0.040741 + (0.075867 * features[0]) + (0.009483 * features[2]) + (0.602192 * features[3]) + (0.047417 * features[4]))
    total += 0.435059 * max(0.0, -0.162354 + (0.002672 * features[0]) + (0.133610 * features[2]) + (0.026722 * features[3]) + (-0.339369 * features[4]))
    total += 0.478760 * max(0.0, -0.001534 + (-0.031738 * features[0]) + (1.007690 * features[2]) + (-0.126953 * features[4]))
    total += -0.549316 * max(0.0, -0.113037 + (-0.077599 * features[0]) + (-0.144112 * features[2]) + (1.407860 * features[3]) + (-0.055428 * features[4]))
    total += 0.387207 * max(0.0, 0.303711 + (0.023994 * features[0]) + (0.609459 * features[2]) + (-0.076782 * features[3]) + (0.235146 * features[4]))
    total += -0.844238 * max(0.0, 0.081787 + (0.006409 * features[0]) + (-0.813904 * features[2]) + (-0.044861 * features[3]) + (0.070496 * features[4]))
    return total

def odoo_seasonal_promo(features: list[float]) -> float:
    """Certified CPRN rule (domain=[-1.0, 1.0]^6, formal bound <= 0.00503)."""
    for v in features:
        if v < -1.0 or v > 1.0:
            raise ValueError("Input outside certified Odoo contract domain D=[-1, 1]^6")
    total = 0.000502
    total += 0.361816 * max(0.0, -0.016785 + (0.091928 * features[0]) + (0.069489 * features[2]))
    total += 0.649902 * max(0.0, -0.250000 + (0.956017 * features[0]) + (0.963604 * features[2]))
    return total
