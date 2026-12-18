import FLiToMLX
import FLiToPlugin
import GaeaPluginKit

// The plugin's worker: FLiToPlugin's definition over GPP (GaeaPluginKit). `--manifest <path>` writes manifest.json.
// FLiTo's gates are exact fp32: MLX reads its TF32 switch once per process, so it is set before anything runs.
FLiTo.disableTF32()
await GaeaPluginMain.run(flitoPlugin)
