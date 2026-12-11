# Environment fingerprints

One file per physical measurement session: `YYYYMMDD_<host>.txt`. Capture it **before** the
session and commit it with the results (the `baseline_regression` convention).

Suggested fields: date, host, git rev + status, camera model and firmware, RealSense SDK version,
depth-stream and IR-stream resolutions / frame rates / presets, mount geometry (distance marks,
angles), lighting (indoor/outdoor, approximate lux), printer model / paper / ink, and the test-chart
version and hash.
