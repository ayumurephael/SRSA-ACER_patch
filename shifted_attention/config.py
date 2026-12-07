"""Serialized architecture and execution settings for the SRSA family."""
from dataclasses import asdict, dataclass
from typing import ClassVar

ARCHITECTURE_ID = "dual-stream-srsa-v1"
SYSTEMS = ("F", "B", "A", "H192", "H512", "Kmerge")


@dataclass(frozen=True)
class ModelConfig:
    expected_architecture: ClassVar[str] = ARCHITECTURE_ID
    architecture_id: str = ARCHITECTURE_ID
    system: str = "F"
    patch_width: int = 8
    blocks: int = 8
    stream_width: int = 512
    temporal_heads: int = 8
    relation_heads: int = 8
    readout_heads: int = 8
    route_slots: int = 2
    route_dim: int = 64
    lag_radius: int = 8
    tau_min: float = 0.05
    root_seeds: int = 4
    point_seeds: int = 2
    aux_reconstruction: bool = True
    channel_chunk_size: int = 16
    source_chunk_size: int = 64
    time_chunk_size: int = 64
    patch_chunk_size: int = 8
    checkpoint_blocks: bool = True
    checkpoint_decoder: bool = True

    def __post_init__(self):
        if self.architecture_id != self.expected_architecture or self.system not in SYSTEMS:
            raise ValueError("Unrecognized architecture or comparison system")
        sizes = (self.patch_width, self.blocks, self.stream_width, self.temporal_heads,
                 self.relation_heads, self.readout_heads, self.route_slots, self.route_dim,
                 self.root_seeds, self.point_seeds, self.patch_chunk_size, self.time_chunk_size,
                 self.channel_chunk_size, self.source_chunk_size)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Model dimensions and tile sizes must be positive integers")
        if (self.stream_width % 2 or self.stream_width % self.temporal_heads
                or self.stream_width % self.relation_heads or self.final_width % self.readout_heads):
            raise ValueError("Incompatible feature and attention head dimensions")
        if type(self.lag_radius) is not int or self.lag_radius < 0 or not 0 < self.tau_min < 0.1:
            raise ValueError("Invalid lag radius or inverse-temperature floor")
        if self.route_slots == 1 and self.route_dim != self.stream_width // self.relation_heads:
            raise ValueError("Single-slot routing reuses the matching Q/K projections")
        if self.merge_slots and self.route_slots != 2:
            raise ValueError("Kmerge requires two independently constructed slots")
        if self.shifted_control and self.relation_heads not in (6, 8):
            raise ValueError("The matched shifted controls use six or eight fixed offsets")

    @property
    def final_width(self):
        return 2 * self.stream_width

    @property
    def merge_slots(self):
        return self.system == "Kmerge"

    @property
    def shifted_control(self):
        return self.system in ("B", "H192", "H512")

    @property
    def shifts(self):
        return (0, -1, 1, -2, 2, -4, 4, -8)[:self.relation_heads]

    @classmethod
    def for_system(cls, name, *, stream_width=None):
        """Production preset. Routing and matching use the same per-head width."""
        width = stream_width if stream_width is not None else (192 if name == "H192" else 512)
        heads = 6 if name == "H192" else 8
        if type(width) is not int or width <= 0 or width % heads:
            raise ValueError(f"stream_width must be positive and divisible by {heads}")
        if name in ("H192", "H512") and width != int(name[1:]):
            raise ValueError(f"{name} has a fixed historical stream width")
        return cls(system=name, stream_width=width, temporal_heads=heads, relation_heads=heads,
                   readout_heads=heads, route_dim=width // heads,
                   aux_reconstruction=name not in ("A", "H192", "H512"))

    @classmethod
    def fixture(cls):
        return cls(stream_width=16, temporal_heads=2, relation_heads=2, readout_heads=2,
                   route_dim=8, blocks=1, patch_chunk_size=2)

    @classmethod
    def from_checkpoint(cls, config):
        if not isinstance(config, dict) or config.get("architecture_id") != cls.expected_architecture:
            raise ValueError("Checkpoint must declare the SRSA architecture")
        missing = asdict(cls()).keys() - config.keys()
        if missing:
            raise ValueError(f"Incomplete SRSA model_config: {sorted(missing)}")
        return cls(**config)


@dataclass(frozen=True)
class ACERConfig(ModelConfig):
    """Strictly versioned config for the patch evidence + conditional RCA head."""
    expected_architecture: ClassVar[str] = "srsa-acer-patch-w256-v1"
    architecture_id: str = expected_architecture
    expected_mode: ClassVar[str] = "temporal_softmax"
    normalization_mode: str = expected_mode
    stream_width: int = 256
    route_dim: int = 32
    acer_radius: int = 8
    pool_inverse_temperature: float = 1.0
    # Outer Q/gate/FFN recomputation tiles; internal score tiles are smaller.
    acer_channel_tile: int = 32
    acer_query_tile: int = 256

    def __post_init__(self):
        super().__post_init__()
        if self.normalization_mode != self.expected_mode:
            raise ValueError(f"{self.architecture_id} requires normalization_mode={self.expected_mode}")
        if self.system != "F" or self.point_seeds != 2:
            raise ValueError("SRSA-ACER requires backbone F and two evidence seeds")
        if type(self.acer_radius) != int or self.acer_radius < 0:
            raise ValueError("Invalid ACER relative lag radius")
        if self.pool_inverse_temperature != 1.0:
            raise ValueError("Production specification uses fixed inverse temperature 1")
        if any(type(n) != int or n < 1 for n in (self.acer_channel_tile,self.acer_query_tile)):
            raise ValueError("ACER tile sizes must be positive integers")

    @classmethod
    def for_system(cls, name, *, stream_width=None):
        if name != "F" or stream_width not in (None, 256):
            raise ValueError("The production SRSA-ACER preset is F with stream_width=256")
        return cls()


    @classmethod
    def from_checkpoint(cls, config):
        # Early v1 checkpoints predate the explicit operator tag.
        if cls is ACERConfig and isinstance(config, dict) and "normalization_mode" not in config:
            config = {**config, "normalization_mode": cls.expected_mode}
        return super().from_checkpoint(config)


@dataclass(frozen=True)
class SlotACERConfig(ACERConfig):
    """All receivers compete for each evidence patch before time normalization."""
    expected_architecture: ClassVar[str] = "srsa-acer-patch-w256-v2"
    architecture_id: str = expected_architecture
    expected_mode: ClassVar[str] = "slot_channel_time"
    normalization_mode: str = expected_mode
    acer_query_tile: int = 64
    acer_key_tile: int = 32
    acer_backend: str = "auto"

    def __post_init__(self):
        super().__post_init__()
        if type(self.acer_key_tile) is not int or self.acer_key_tile < 1:
            raise ValueError("ACER evidence tile must be a positive integer")
        if self.acer_backend not in ("auto", "triton", "dense", "tiled"):
            raise ValueError("Unknown slot attention backend")


def config_from_checkpoint(data):
    if isinstance(data, dict) and data.get("architecture_id") == SlotACERConfig.expected_architecture:
        return SlotACERConfig.from_checkpoint(data)
    if isinstance(data, dict) and data.get("architecture_id") == ACERConfig.expected_architecture:
        return ACERConfig.from_checkpoint(data)
    return ModelConfig.from_checkpoint(data)
