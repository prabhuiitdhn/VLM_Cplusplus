# Job search notes (snapshot: 2026-12-17)

Goal: Staff-level **machine vision / VLM / perception**, or **forward-deployed engineer (edge AI)**, using this repo as evidence of
on-device inference skills (ONNX Runtime, TensorRT, llama.cpp, quantization, KV-cache) in C++.

## How this list was made (and its limits)

I queried the **public job-board APIs** (Greenhouse, Lever, Ashby) of about 70 company names; 15 Greenhouse boards, 3 Lever boards and 10 Ashby boards answered.
That is a *sample*, not the market: LinkedIn, Workday/SuccessFactors sites (NVIDIA, Qualcomm, Ambarella, Bosch, Continental/Aumovio, ZF, Valeo, Mobileye...) and
many smaller European firms were **not checked**. Postings close quickly - open the links and confirm before you plan around any of them.
Pay figures are **the base salary ranges stated in each posting (USD)**, not total compensation (equity and bonus come on top at most US companies).

## A. Best matches found (technical, staff level)

| Company | Role | Location (as posted) | Stated base pay | Link |
|---|---|---|---|---|
| Waymo | Senior Staff ML Engineer, **LLM/VLM Model Architecture & Optimization** | Mountain View / SF | 298k-368k | [apply](https://careers.withwaymo.com/jobs?gh_jid=8022298) |
| Waymo | Staff ML Engineer, **Vision-Language Foundation Models** | Mountain View | 251k-310k | [apply](https://careers.withwaymo.com/jobs?gh_jid=8080909) |
| Waymo | Staff Tech Lead, ML Data Infrastructure and **Inference Platform** | Mountain View | 251k-310k | [apply](https://careers.withwaymo.com/jobs?gh_jid=8142863) |
| Waymo | Staff Tech Lead, Perception, Pre-training & **Distillation** | Mountain View / SF | not shown | [apply](https://careers.withwaymo.com/jobs?gh_jid=8172377) |
| Anduril | **Staff ML Engineer, Computer Vision** | Irvine, CA | 220k-330k | [apply](https://boards.greenhouse.io/andurilindustries/jobs/4927589007) |
| Agility Robotics | **Senior Staff AI Software Engineer, Perception** | Fremont/Salem/Pittsburgh hybrid; "Remote" listed | 238k-372k | [apply](https://www.agilityrobotics.com/about/job-post?gh_jid=6138661004) |
| Agility Robotics | Staff AI Engineer, Perception | hybrid (US offices) | 207k-323k | [apply](https://www.agilityrobotics.com/about/job-post?gh_jid=5973040004) |
| Agility Robotics | Senior Staff Software Engineer, **Perception Sensors** | Remote | not shown | [apply](https://www.agilityrobotics.com/about/job-post?gh_jid=6236599004) |
| Figure AI | **Staff AI Inference and Acceleration Engineer** | San Jose, CA | not shown | [apply](https://job-boards.greenhouse.io/figureai/jobs/4692572006) |
| Torc Robotics | Staff ML Engineer, BEV / Multi-Modal Perception | Remote (US) / Ann Arbor | 215k-259k | [apply](https://job-boards.greenhouse.io/torcrobotics/jobs/8720904002) |
| Kodiak | Staff Autonomy Engineer, Perception | Mountain View | 200k-255k | [apply](https://job-boards.greenhouse.io/kodiak/jobs/4154988009) |
| Anduril | Senior Computer Vision Engineer, Space | Costa Mesa / Washington DC | 191k-254k | [apply](https://boards.greenhouse.io/andurilindustries/jobs/5016343007) |

These are almost all **US-based** and need US work authorization or a sponsored relocation. They are still valuable as a *map of what staff-level
VLM/perception/inference jobs ask for* - read two or three job descriptions in full and compare with the guides in [`docs/`](README.md).

## B. Europe, remote and forward-deployed roles found

| Company | Role | Location | Notes | Link |
|---|---|---|---|---|
| Helsing | **Staff AI Research Engineer - 3D Computer Vision** | Munich / Berlin / London / Paris | defence AI, research-heavy; pay not published | [apply](https://helsing.ai/jobs/5028718101?gh_jid=5028718101) |
| Helsing | **Multimodal Sensing and Fusion Engineer** | Berlin / London / Munich | sensor fusion; close to your radar+camera background | [apply](https://helsing.ai/jobs/4938743101?gh_jid=4938743101) |
| Helsing | **Deployed AI Engineer** | Berlin / London / Munich / Paris | forward-deployed style role | [apply](https://helsing.ai/jobs/4516967101?gh_jid=4516967101) |
| Wayve | Senior ML Engineer, Vision Models; Staff ML Engineer roles | London (many US/Sunnyvale) | autonomous driving; filter for London | [board](https://jobs.ashbyhq.com/wayve) |
| Roboflow | **Forward Deployed Engineer - Singapore** (also US remote) | Singapore / remote | computer-vision platform; edge deployment of vision models is core | [apply](https://jobs.ashbyhq.com/roboflow/20dc3e3b-3409-48b0-88c2-c03fe87397cc) |
| Encord | Forward Deployed Software Engineer | London | vision data platform | [apply](https://jobs.ashbyhq.com/encord/3217ff0b-692c-434d-937c-d3ea22642952) |
| Perplexity | Member of Technical Staff, **AI Inference Engineer** | London | LLM serving/inference, not edge | [apply](https://jobs.ashbyhq.com/Perplexity/e4777627-ff8f-4257-8612-3a016bb58592) |
| OpenAI | Forward Deployed Engineer | Munich / Paris / Dublin / London | customer-facing LLM deployment, not edge vision | [apply](https://jobs.ashbyhq.com/openai/05223b5a-5ff1-4fe7-9f97-4ef7fc68b8ef) |
| Cohere | Forward Deployed Engineer (Europe) | Europe | agentic/LLM platform, not edge vision | [apply](https://jobs.ashbyhq.com/cohere/2d256112-b336-4539-8133-a0bf7f6698f0) |
| Palantir | Deployment Strategist / forward-deployed roles | London, Munich/Germany, Singapore, Tokyo... | customer deployment, mostly data platform; read the JD | [board](https://jobs.lever.co/palantir) |

"Forward deployed engineer" means different things: at Anduril and Helsing it can mean getting AI to run on real hardware in the field (edge AI, sensors, constrained
compute); at OpenAI/Cohere/Palantir it is mainly customer-facing LLM/data-platform integration. Check the job description for the words *edge, embedded, sensor,
inference, C++* before you invest time.

## C. Reality check on pay

* Stated US **base** ranges for staff-level ML/perception/VLM roles above: roughly **200k-370k USD**, with Waymo's VLM/LLM optimization roles at the top (251k-368k).
  Equity/bonus not included.
* I could not find published pay for the European postings. As general market knowledge (not verified here) staff-level compensation in Germany/UK is clearly below US
  levels, and roles hired in India are lower again; check Levels.fyi, Glassdoor and the German "Gehaltsrahmen" of the specific company.
* Remote roles open to India-based candidates are rare in this niche because hardware access, export controls (defence) and work authorization restrict them. Expect
  hybrid or relocation, or contractor arrangements.
* Visa is the main gate for US/UK/Germany roles: ask the recruiter early about sponsorship (US H-1B/O-1, Germany EU Blue Card, UK Skilled Worker).

## D. How this repo maps to what those job descriptions ask for

| Typical requirement | Evidence in this repo |
|---|---|
| Optimize VLM/LLM inference (quantization, KV-cache, latency/throughput) | files 01, 03, 06-09; measured TTFT/tokens-per-second tables; [`docs/`](README.md) |
| C++ inference deployment | C++17 pipeline with own tokenizer, image preprocessing, KV-cache generate loop |
| Multiple runtimes and trade-offs (ORT / TensorRT / llama.cpp / vLLM) | files 01-05, one guide each with interview questions |
| Low-precision (INT8/FP8/INT4) understanding | files 06-08: implemented and measured on real weights |
| Serving at scale (batching, paged cache) | files 04, 05, 09 (concepts + client + simulation) |
| Sensor fusion / safety-critical perception | your Continental experience (radar + camera, ASIL-D anomaly detector on Ambarella CV3) - **this is your differentiator** |

**Honest gaps to close in the month:** (1) run TensorRT on a real GPU and report numbers; (2) measure a GPU baseline (vLLM or TensorRT-LLM) on a rented cloud GPU;
(3) the detector -> tracker -> VLM gating demo (event-triggered VLM) with a measured saving; (4) one design story at *staff scope* (team, trade-offs, decision, impact);
(5) a short write-up/blog of the benchmark table.

## E. Where to look next (not checked live)

* **Edge-AI silicon/software:** NVIDIA (Jetson/DRIVE/TensorRT), Qualcomm (Bengaluru, Hyderabad), Ambarella (Bengaluru), Hailo, Axelera AI, Luxonis, Texas Instruments, Arm, Mobileye.
* **Automotive / ADAS (India + Europe):** Bosch, Continental/Aumovio, ZF, Valeo, Aptiv, Mercedes-Benz R&D, BMW, Wayve, Mobileye.
* **Machine vision hardware (Europe):** Basler, MVTec, Zeiss, Cognex, Siemens, Teledyne, Sick.
* **Defence/robotics (forward deployed + edge):** Helsing, Quantum Systems, Anduril, Shield AI, Skydio.
* **Search strings (LinkedIn / company sites):** `"edge AI" "forward deployed"`, `"on-device inference" staff`, `"TensorRT" "C++" perception`, `"VLM" "inference optimization"`,
  `"computer vision" staff "embedded"`, `"model deployment" jetson`, `"perception" "sensor fusion" principal`.
* Use filters: location *Germany / Netherlands / UK / India / Remote*, seniority *Staff / Principal*, posted *last 2 weeks*, and ask for **visa sponsorship** roles.

## F. Application checklist

* Resume: lead with the Ambarella production deployment and ASIL-D work; add this repo as "C++ edge VLM inference lab" with 3-4 measured numbers; be explicit about what
  was measured (ONNX Runtime, llama.cpp) and what was only compile-checked (TensorRT).
* Put the GitHub link at the top and make sure the README works from scratch (it does: see the quick start).
* Tailor 1 paragraph per application: quote two requirements from the job description and point to the matching guide or experiment.
* Prepare 4 staff-level stories (technical decision with trade-offs, influence without authority, mentoring, a failure) - see [`INTERVIEW_QUESTIONS.md`](INTERVIEW_QUESTIONS.md).
