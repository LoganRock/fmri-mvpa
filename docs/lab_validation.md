# Lab workflow validation

The [lab quick start](lab_quickstart.md) describes the study-server commands and distinguishes the Jülich-Brain v3.0 study registration from the FSL-bundled atlas pilot.

The Linux preflight imported all nine declared Python dependencies. Synthetic registration used stand-ins for the seven external registration executables. The same launcher generated the native masks, built the binary GLM mask, ran the primary 24-trial LSS profile, computed coverage and exact synthetic inference, and wrote the HTML report and Holm map files. The test used paths containing spaces. Running the same command with resume preserved the completed outputs. Changing the variant on resume produced an error. The 16-participant synthetic group fixture also passed its verification checks.

All 31 repository tests passed, including the added pilot registration cases. The valid-draw H1 mode retains diagnostic tails in the output while the confirmatory Holm family uses the preregistered fixed-center H1 results. Contributor branches retain their history.

At intake, verify lab module names and versions, the delivered data and atlas/template pairing, and visual registration QC. Verify full randomization runtime, storage and job scheduling on the study server under E3.
