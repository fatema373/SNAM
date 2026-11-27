# Interrupted implementation preflight

These files were archived when the two workers were stopped during data preparation. Review identified a shared temporary-file name in metadata writes. The corrected run uses unique temporary files and atomic replacement, including source snapshots and shared sample audits. This preflight is not included in the reported model results.

Current outputs are in `../joint_all_models/`. Input data and earlier experiments were preserved.
