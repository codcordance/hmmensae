points = {
    "N": [
        1,
        2,
        3,
        4,
        5,
        6,
        8,
        10,
        12,
        14,
        16,
        18,
        20,
        22,
        24,
        28,
        32,
        40,
        48,
        64,
        80,
        100,
        128,
        160,
        256,
    ],
    "L": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 32, 40, 48, 64, 128],
    "W": [
        1,
        2,
        3,
        5,
        8,
        10,
        15,
        20,
        25,
        30,
        35,
        40,
        45,
        50,
        60,
        70,
        80,
        90,
        100,
        110,
        120,
        130,
        140,
        160,
        192,
        256,
    ],
    "lr": [
        0.00001,
        0.000015,
        0.00002,
        0.00003,
        0.00004,
        0.00005,
        0.00006,
        0.00008,
        0.0001,
        0.00012,
        0.00015,
        0.0002,
        0.0003,
        0.0005,
        0.001,
    ],
    "method": ["multinomial", "stratified", "residual"],
    "mode": ["noresample", "bootstrap", "grup"],
    "schedule": ["linear", "cosine", "exp", "warmcos"],
    "D": [8, 16, 32, 64, 128, 256, 512],
    "H": [8, 16, 32, 64, 128, 256],
}
baseline = {"N": 20, "L": 5, "W": 40, "lr": 0.0001, "D": 128, "H": 32}
points["N"].append(15)


def make(seed):
    if seed < 8:
        yield dict(id=f"reference_{seed:02}", seed=seed, reference=True)
        yield dict(id=f"native_{seed:02}", seed=seed, native=True)
        for key, values in points.items():
            for value in values:
                if value != baseline.get(key):
                    yield {
                        "id": f"{key}{value}_{seed:02}",
                        "seed": seed,
                        key: value,
                        "native": key in ("H", "D"),
                    }
    yield dict(id=f"curve_{seed:02}", seed=seed, frames=1000000)


def tuned(seed):
    return dict(
        id=f"gruq{seed}",
        seed=seed,
        frames=900000,
        D=256,
        H=128,
        N=5,
        L=6,
        W=80,
        mode="gruq",
        schedule="warmcos",
        native=True,
        tuned=True,
    )


def jobs():
    for seed in range(20):
        yield from make(seed)
    for seed in range(300, 304):
        yield tuned(seed)
