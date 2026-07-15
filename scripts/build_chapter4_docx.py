from pathlib import Path
from copy import deepcopy
from docx import Document
from docx.enum.text import WD_BREAK, WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches, Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

SOURCE = Path("/Users/king/Documents/school/Final-Design and Implementation of a Compiler-Driven Domain-Specific Language for Heterogeneous CPU–GPU Task Scheduling - DAVID-DADA.docx")
OUTPUT = Path("/Users/king/Documents/school/hto/docs/thesis/Chapter-Four-Implementation-and-Results-DAVID-DADA.docx")

doc = Document(SOURCE)
reference = next(p for p in doc.paragraphs if p.text.strip() == "REFERENCES")
anchor = reference._p


def move_before(element):
    anchor.addprevious(element)


def paragraph(text="", style=None, bold_lead=None):
    p = doc.add_paragraph(style=style)
    if bold_lead and text.startswith(bold_lead):
        p.add_run(bold_lead).bold = True
        p.add_run(text[len(bold_lead):])
    else:
        p.add_run(text)
    move_before(p._p)
    return p


def heading(text, level):
    return paragraph(text, f"Heading {level}")


def page_break():
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)
    move_before(p._p)


def table(headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:color"), "B7B7B7")
        borders.append(element)
    t._tbl.tblPr.append(borders)
    for i, value in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = value
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for run in cell.paragraphs[0].runs:
            run.bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    if widths:
        for row in t.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Inches(width)
    # Repeat the header when a long research table crosses a page and prevent
    # individual rows from being split between pages.
    header_properties = t.rows[0]._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    header_properties.append(repeat)
    for row in t.rows:
        properties = row._tr.get_or_add_trPr()
        properties.append(OxmlElement("w:cantSplit"))
    move_before(t._tbl)
    return t


page_break()
heading("CHAPTER FOUR", 1)
heading("IMPLEMENTATION, EXPERIMENTAL RESULTS AND DISCUSSION", 1)

heading("4.1 Introduction", 2)
paragraph(
    "This chapter presents the implementation and empirical evaluation of HTO, a compiler-driven, pipeline-oriented domain-specific language for heterogeneous CPU–GPU task scheduling. The chapter has two purposes. First, it explains how the language, compiler, intermediate representations, LLVM CPU backend, Metal GPU backend, residency-aware runtime and scheduling algorithms were realised as one executable system. Second, it evaluates the scheduling policies under a fixed and reproducible protocol. The discussion is restricted to evidence produced by the implemented system and the accepted hash-linked datasets; features that are not implemented are not treated as experimental contributions."
)
paragraph(
    "The implementation changed the originally proposed NVIDIA-specific backend to Apple Metal because development and evaluation were performed on an Apple Silicon MacBook. This substitution does not alter the central research problem: the scheduler must still decide whether a task should execute on a latency-oriented CPU or a throughput-oriented GPU while accounting for kernel-launch overhead, data residency, communication, dependency order and task granularity. It does, however, constrain the external validity of the results. Consequently, all GPU findings in this chapter are reported as Metal results on the stated Apple platform and are not presented as CUDA measurements."
)

heading("4.2 Implementation Environment", 2)
paragraph(
    "HTO was implemented primarily in Zig 0.16.0. Zig provides explicit memory management, direct interoperability with C libraries, deterministic build configuration and a suitable systems-programming environment for compiler and runtime development. LLVM 21.1.8 provides target-aware CPU code generation and optimisation. The GPU backend emits Metal Shading Language and invokes Apple Metal through a small Objective-C bridge. The accepted publication measurements were collected on an Apple M4 Pro system running macOS 26.3.1. The evaluation manifest records the compiler versions, operating system, program suite, random seed, repetition counts and SHA-256-linked substudies. Memory capacity was not recorded in the accepted aggregate manifest and is therefore not invented in this chapter."
)
table(
    ["Component", "Implementation choice", "Role in HTO"],
    [
        ["Implementation language", "Zig 0.16.0", "Frontend, IRs, schedulers, runtime, benchmarks and CLI"],
        ["CPU compiler", "LLVM 21.1.8", "Verified native IR, default<O3> optimisation and shared-library execution"],
        ["GPU compiler", "Apple Metal", "Metal shader emission, command buffers, events and GPU execution"],
        ["Development platform", "Apple M4 Pro; macOS 26.3.1", "Single-machine CPU–GPU experimental platform"],
        ["Studio", "React, TypeScript and Vite", "Local diagnostic compiler workbench and artifact viewer"],
        ["Measurement output", "CSV, JSON, SVG and SHA-256 manifests", "Raw observations, summaries, plots and provenance"],
    ],
    [1.35, 1.8, 3.0],
)
paragraph("Table 4.1: Principal implementation technologies and responsibilities")

heading("4.3 HTO System Implementation", 2)
heading("4.3.1 Frontend and semantic analysis", 3)
paragraph(
    "The frontend follows a conventional deterministic compiler structure: lexical analysis, recursive-descent parsing, abstract syntax tree construction and semantic analysis. The lexer recognises declarations, scalar and container types, placement annotations, arithmetic and comparison operators, bounded loops, parallel loops, conditionals, assignments and function calls. The parser constructs typed source-level nodes for pure scalar functions, tasks and pipelines. Source spans are retained so semantic errors can identify both the location and the violated language rule."
)
paragraph(
    "The semantic analyser validates symbol resolution, duplicate declarations, parameter and output conflicts, expression compatibility, indexing, function-call arity, return types and all-path returns. It also performs definite-assignment analysis for task outputs. A task that declares an output is rejected when any reachable path can complete without writing that output. This restriction is important because pipeline edges represent concrete buffer production; allowing a conditionally absent output would make the dependency and residency model ambiguous. Explicit GPU placement is also checked structurally. A GPU task must expose a supported parallel iteration form and GPU-safe operations. Invalid source programs terminate before code generation and return a distinct semantic-analysis failure code."
)

heading("4.3.2 Language execution profiles", 3)
paragraph(
    "The executable language is divided into explicit profiles rather than claiming identical support for every declared scalar type. The portable CPU–GPU profile contains i32, u32 and f32. These values are supported by the reference interpreter, LLVM backend, Metal backend, automatic scheduler and benchmark runners. The extended CPU profile adds i64, u64 and f64 for structured tasks and pure functions. Wider values lower through Kernel IR and LLVM and execute natively on the CPU. Automatic scheduling marks these tasks as Metal-ineligible instead of silently narrowing them. This preserves type correctness and gives the scheduler a reliable legality constraint."
)

heading("4.3.3 Graph IR and dependency construction", 3)
paragraph(
    "After semantic validation, the compiler lowers the program to Graph IR. Each task becomes a node. External inputs and task outputs become typed buffer records, while producer–consumer relations become directed dependency edges labelled with the relevant buffer. The graph is required to be acyclic. Graph IR retains placement intent, symbolic or resolved shape information, task effects, structured task bodies and a GPU-legality flag. This representation is deliberately above backend-specific code because scheduling must occur before CPU or GPU lowering."
)
paragraph(
    "Graph construction also separates language semantics from runtime policy. An @cpu or @gpu annotation is a placement constraint; @auto grants placement authority to the scheduler. This distinction is enforced in the research suite. For example, an explicitly GPU-placed vector-addition program is useful as a backend demonstration but is excluded from automatic-scheduler accuracy claims. The research version uses @auto so a CPU or GPU decision is genuinely made by the evaluated policy."
)

heading("4.3.4 Kernel IR and structured computation", 3)
paragraph(
    "Kernel IR represents the executable computation associated with each graph task. Fixed operations such as map, reduction, matrix multiplication and stencil remain available, but structured kernels additionally preserve user-authored local variables, assignments, conditionals, sequential loops, parallel loops, indexing and calls to pure helper functions. Keeping Graph IR and Kernel IR distinct prevents low-level loop transformations from destroying pipeline dependency information. The conformance suite currently contains 102 compiler, runtime, scheduler and CLI tests, including valid nested calls and loops as well as intentionally invalid definite-assignment, undefined-call, incomplete-return and GPU-structure fixtures."
)

heading("4.3.5 LLVM CPU backend", 3)
paragraph(
    "The CPU backend converts Kernel IR into LLVM IR using the LLVM C API. Generated modules receive the host target triple and data layout, are verified, and are optimised with LLVM's default<O3> pipeline. Structured loops become basic blocks, branches and phi nodes; typed indexing becomes in-bounds pointer arithmetic; pure HTO functions become native LLVM functions and calls. Integer signedness determines comparison and division instructions. Floating-point lowering supports f32 and f64, including explicit extension and truncation where permitted by the type checker."
)
paragraph(
    "For execution, the compiler emits a native object and shared library. The runtime loads the library once for a measurement session, resolves task symbols and calls them through typed C-compatible function signatures. Library loading is measured separately from kernel execution so repeated benchmark samples do not incorrectly include dynamic-loader setup. Every compiled result is compared with the typed CPU reference interpreter before it can be retained as performance evidence."
)

heading("4.3.6 Metal GPU backend", 3)
paragraph(
    "The Metal backend emits one shader entry point for each GPU-eligible task. Parallel iteration indices are mapped to Metal thread identifiers, while HTO arrays and matrices are represented through typed device buffers. The runtime maintains a persistent Metal device and command queue, submits command buffers without imposing a global barrier after every operation, and uses completion events to release dependent tasks. Unsupported scalar types or task structures are rejected by legality analysis and therefore cannot be selected by an automatic policy."
)
paragraph(
    "Metal code emission and Metal execution are reported separately in the Studio. Successfully producing shader text proves backend lowerability, but does not prove that a particular run executed on the GPU. The executed device is obtained from the actual scheduler plan and runtime trace. This distinction prevents a generated GPU artifact from being misrepresented as runtime evidence."
)

heading("4.3.7 Residency-aware heterogeneous runtime", 3)
paragraph(
    "The runtime tracks whether each buffer is valid on the host, valid on the GPU or synchronised on both. A CPU task materialises its inputs on the host; a GPU task materialises its inputs on the device. Outputs invalidate stale copies on the other device. Transfers are inserted at real device boundaries and delayed until a consumer requires the data. Thus two adjacent GPU tasks can reuse an intermediate device buffer without an unnecessary GPU-to-CPU-to-GPU round trip."
)
paragraph(
    "The concurrent executor uses dependency counters, a synchronised ready queue, persistent CPU workers and per-task completion events. Successors are released when their own predecessors finish rather than at a whole-wave barrier. The implementation therefore permits independent CPU and GPU tasks to overlap when the graph exposes sufficient ready width. Correctness remains dependency-driven: overlap cannot bypass producer–consumer ordering."
)

heading("4.3.8 Scheduling algorithms", 3)
paragraph(
    "Eight policies are implemented for functional comparison: CPU-only, GPU-only, threshold, ordinary analytical cost-based, guarded cost-based, locality-aware, HEFT and CPOP. The publication regret table currently compares six device-selection policies because HEFT and CPOP were integrated after the accepted calibrated dataset was generated. They are implemented and conformance-tested, but no retrospective HEFT or CPOP performance numbers are fabricated. A new fixed-protocol run is required before adding them to the quantitative publication table."
)
table(
    ["Policy", "Decision basis", "Primary purpose"],
    [
        ["CPU-only", "All legal tasks use CPU", "CPU baseline"],
        ["GPU-only", "All GPU-legal tasks use GPU", "GPU baseline and overhead exposure"],
        ["Threshold", "Input work compared with calibrated cutoff", "Low-overhead automatic placement"],
        ["Cost-based", "Predicted compute, launch and transfer time", "Analytical device selection"],
        ["Guarded cost", "Cost model plus size and speedup guards", "Avoid fragile GPU decisions"],
        ["Locality-aware", "Cost plus device-transition penalty", "Reduce pipeline transfer ping-pong"],
        ["HEFT", "Upward rank and earliest finish time", "DAG-aware heterogeneous scheduling"],
        ["CPOP", "Critical path pinned to a selected processor", "Critical-path-aware scheduling"],
    ],
    [1.25, 2.3, 2.6],
)
paragraph("Table 4.2: Implemented HTO scheduling policies")

heading("4.3.9 Diagnostic Studio and execution boundary", 3)
paragraph(
    "The HTO Studio is a local diagnostic workbench rather than a public multi-tenant execution service. It presents a highlighted source editor, examples, runtime bindings, compiler health indicators, keyboard execution and replayable artifacts for the AST, Graph IR, LLVM IR, Metal shader and runtime output. Each artifact originates from the real HTO binary. The bridge spawns the compiler directly without a shell, limits source size to 64 KiB, limits request bodies, terminates processes after 15 seconds and exposes only whitelisted repository documentation and recorded results. These controls make local demonstration safer and reproducible, but they are not presented as sufficient isolation for executing arbitrary untrusted Internet submissions. A public service would require operating-system or virtual-machine sandboxing, authentication, quotas and audit logging."
)

heading("4.4 Experimental Method", 2)
heading("4.4.1 Workloads and variables", 3)
paragraph(
    "The scheduler evaluation uses vector addition, reduction, a multi-stage SAXPY pipeline and rectangular matrix multiplication. Together these represent memory-bound element-wise work, synchronisation-sensitive aggregation, pipeline locality and compute-intensive matrix operations. The calibrated linear training sizes were 512, 2,048, 8,192, 32,768, 131,072, 524,288 and 2,097,152 elements. Held-out evaluation sizes were 1,024, 4,096, 16,384, 65,536, 262,144 and 1,048,576 elements. Matrix training and evaluation shapes were separately disjoint so shape-specific work could not leak from calibration into evaluation."
)
paragraph(
    "The independent variables were scheduling policy, workload, input size or matrix shape, DAG width and worker count. Dependent variables included end-to-end latency, kernel time, transfer time, scheduler overhead, device transitions, bytes transferred, empirical regret and correctness. Hardware, compiler revision, benchmark preset, warm-up count, measured repetition count, bootstrap count and random seed were controlled within a study."
)

heading("4.4.2 Measurement and statistical protocol", 3)
paragraph(
    "Every configuration used ten warm-up executions followed by thirty measured repetitions. Policy order was randomised within rounds to reduce systematic bias from thermal drift, frequency variation and background activity. Arithmetic means were accompanied by non-parametric bootstrap 95% confidence intervals using 5,000 bootstrap iterations. Worker studies used paired observations and reported paired speedup intervals and Cohen's dz. No conclusion in this chapter is based on the fastest individual repetition."
)
paragraph(
    "Scheduler quality is expressed using empirical regret. For a program and input case c, let T(p,c) be the observed mean execution time for policy p, and let T*(c) be the smallest observed mean among the implemented comparison policies for that same case. The regret ratio is R(p,c) = T(p,c) / T*(c). A ratio of 1.0 denotes an empirical-oracle win, while a larger value quantifies the multiplicative performance loss relative to the best measured policy. This oracle is local to the evaluated policy set and is not a proof of globally optimal scheduling."
)

heading("4.4.3 Reproducibility and correctness", 3)
paragraph(
    "Raw CSV and JSON observations, summaries, SVG figures, manifests and SHA-256 checksums are preserved. The calibrated aggregate directory is results/publication/calibrated/evaluation-1783953971892665000. Training and held-out cases are disjoint. Each aggregate record links to its source calibration or scheduler substudy by path and SHA-256 hash. Integer outputs require exact agreement with the reference interpreter; floating-point outputs use declared absolute and relative tolerances. A correctness failure aborts the study instead of recording a fast but incorrect result."
)

heading("4.5 Experimental Results", 2)
heading("4.5.1 Uncalibrated scheduling", 3)
paragraph(
    "The uncalibrated dataset contained 132 scheduler observations, 36 concurrency observations and seven hash-linked substudies. CPU-only produced the lowest aggregate mean regret, 1.011, and won 12 of 22 cases. Ordinary cost-based scheduling had mean regret 3.504 and nine wrong-device selections, while GPU-only had mean regret 23.703, a median of 10.773 and a worst case of 102.107. These values demonstrate that launch and transition overhead made unconditional GPU execution unsuitable for many evaluated workloads."
)
table(
    ["Policy", "Cases", "Mean regret", "Median", "Worst", "Oracle wins", "Wrong device"],
    [
        ["CPU-only", 22, "1.011", "1.000", "1.054", 12, 0],
        ["Threshold", 22, "1.698", "1.023", "5.716", 2, 3],
        ["Guarded-cost", 22, "1.776", "1.038", "5.405", 5, 3],
        ["Locality-aware", 22, "3.381", "1.662", "22.135", 3, 9],
        ["Cost-based", 22, "3.504", "1.970", "18.242", 0, 9],
        ["GPU-only", 22, "23.703", "10.773", "102.107", 0, 16],
    ],
)
paragraph("Table 4.3: Aggregate uncalibrated scheduler regret")
paragraph(
    "The guarded policy reduced the mean regret of ordinary cost-based scheduling from 3.504 to 1.776 and reduced wrong-device selections from nine to three. Its 65,536-element minimum GPU granularity and required predicted GPU speedup of 1.25 prevented several expensive accelerator choices. Nevertheless, threshold remained slightly stronger by aggregate mean. The uncalibrated result therefore rejects any claim that a more detailed analytical model automatically outperforms a simple threshold without target-specific calibration."
)

heading("4.5.2 Calibrated held-out scheduling", 3)
paragraph(
    "Calibration changed the performance of every automatic policy substantially. On held-out sizes and shapes, threshold achieved the lowest mean regret of 1.029 and seven empirical-oracle wins. Guarded-cost followed at 1.040, locality-aware at 1.044, CPU-only at 1.052 and ordinary cost-based at 1.055. Locality-aware produced the lowest automatic-policy worst case, 1.222. GPU-only remained an outlier with mean regret 29.136 and 15 wrong-device selections."
)
table(
    ["Policy", "Mean regret", "Median", "Worst", "Oracle wins", "Wrong device"],
    [
        ["Threshold", "1.029", "1.006", "1.239", 7, 0],
        ["Guarded-cost", "1.040", "1.021", "1.445", 4, 1],
        ["Locality-aware", "1.044", "1.018", "1.222", 4, 0],
        ["CPU-only", "1.052", "1.019", "1.501", 3, 1],
        ["Cost-based", "1.055", "1.028", "1.389", 3, 0],
        ["GPU-only", "29.136", "9.531", "135.137", 1, 15],
    ],
)
paragraph("Table 4.4: Corrected calibrated held-out policy comparison")
paragraph(
    "The progression from uncalibrated to calibrated models is particularly important. Threshold improved from mean regret 1.698 to 1.029; guarded-cost improved from 1.776 to 1.040; locality-aware improved from 3.381 to 1.044; and ordinary cost-based improved from 3.504 to 1.055. Thus, the principal benefit did not arise from adding mathematical complexity alone. It arose from fitting the model to the target platform and applying conservative decision rules where the accelerator advantage was uncertain."
)

heading("4.5.3 Workload-level observations and negative results", 3)
paragraph(
    "Small vector and reduction workloads expose the fixed cost of GPU execution. For vector addition at n = 1,024, threshold achieved a mean of 1,847.17 ns, while GPU-only required 249,620.80 ns and produced regret 135.137. At n = 1,048,576, GPU-only still recorded 3,344,019.50 ns compared with threshold at 1,291,130.63 ns. These measurements show that the integrated GPU did not automatically dominate even at the largest evaluated vector size. This is a required negative result and a central reason for retaining CPU execution as a first-class target."
)
paragraph(
    "Reduction showed the same general warning. At n = 1,024, guarded-cost was the empirical best at 1,309.77 ns, whereas GPU-only required 152,363.83 ns. At n = 1,048,576, CPU-only was best at 528,116.77 ns and GPU-only required 1,827,293.20 ns. The result must not be interpreted as evidence that GPUs are universally poor at reduction; it is evidence that the implemented Metal reduction, launch path, workload sizes and Apple platform did not recover their overhead under this protocol."
)

heading("4.5.4 Pipeline locality", 3)
paragraph(
    "The multi-stage SAXPY pipeline evaluates whether placement decisions preserve intermediate residency. A locality-aware policy adds a penalty when adjacent dependent stages change devices. This encourages consecutive GPU stages to retain device-resident intermediates and consecutive CPU stages to retain host-resident data. The calibrated aggregate result gives locality-aware mean regret 1.044 and the strongest automatic-policy worst case of 1.222. This supports locality as a robustness mechanism, but not as the best mean policy on every workload. Threshold remained better by the predefined aggregate mean criterion."
)

heading("4.5.5 Concurrent DAG execution", 3)
paragraph(
    "The concurrency study used DAGs with measured maximum ready widths of one, two and four. Width-four bounded-worker workloads demonstrated meaningful scaling, while narrow DAGs showed weaker and less consistent benefits. The result is consistent with dependency-limited parallelism: adding workers cannot accelerate a width-one critical chain because only one task is ready at a time. Worker count is therefore an available resource, whereas ready width is the structural opportunity to use that resource. The study avoids claiming that asynchronous execution is always faster; queue coordination and event overhead can dominate when tasks are too small or the graph exposes insufficient parallel work."
)

heading("4.6 Discussion of Research Questions", 2)
paragraph(
    "RQ1 asked when CPU and GPU execution are appropriate. The results show that device suitability depends on workload type, size, launch overhead and transition cost. For the evaluated vector and reduction cases, CPU execution remained highly competitive and frequently superior. GPU-only was therefore not a defensible default on the publication platform."
)
paragraph(
    "RQ2 asked how device selection should be performed. A legality gate must precede performance prediction. Among legal choices, target-specific calibration and conservative guardrails were more important than uncalibrated analytical detail. Threshold was strongest on calibrated aggregate mean, while locality-aware and guarded policies improved robustness in different ways."
)
paragraph(
    "RQ3 asked which scheduling policy performs best. No single policy dominated every case. Threshold achieved the lowest calibrated mean regret, locality-aware achieved the lowest automatic-policy worst case, and guarded-cost made only one classified wrong-device selection. The defensible conclusion is conditional rather than absolute."
)
paragraph(
    "RQ4 asked how transfer overhead can be reduced in pipelines. Graph-level buffer identity and runtime residency tracking permit lazy transfer insertion and intermediate reuse. The locality policy explicitly penalises device switching, while the runtime avoids copying a buffer merely because one GPU task has completed."
)
paragraph(
    "RQ5 asked whether concurrent DAG execution improves performance. Improvement depended on graph width and task granularity. Wider graphs could benefit from multiple workers and CPU–GPU overlap; narrow graphs remained constrained by dependency order. This confirms that concurrency must be evaluated with structural DAG evidence rather than worker count alone."
)

heading("4.7 Reliability, Security and Validity", 2)
paragraph(
    "Reliability is supported by semantic rejection, typed execution, LLVM module verification, Metal legality checks, reference-oracle comparison, deterministic publication presets and a conformance suite. The runtime falls back to CPU for automatic tasks that are not legal on Metal or when a Metal device is unavailable. HEFT, CPOP, threshold, cost-based and locality-aware policies are tested against this legality rule. The Linux CI path links a Metal stub so the non-GPU compiler and runtime remain testable without falsely reporting Metal availability."
)
paragraph(
    "The Studio improves demonstration quality but does not convert HTO into a secure public code-execution platform. Its local bridge avoids shell invocation, limits input sizes and process duration, and whitelists readable artifacts. A public deployment must execute each request inside a strongly isolated sandbox, remove direct repository access, enforce authentication and rate limits, constrain CPU, GPU, memory and output resources, and retain auditable job metadata. Until those controls exist, the correct deployment description is a local compiler workbench."
)
paragraph(
    "Internal validity may still be affected by macOS scheduling, thermal state, dynamic frequency and unified-memory behaviour. Warm-ups, randomised order and repeated observations reduce but do not eliminate these effects. Construct validity is limited because empirical regret is relative to the implemented policy set. External validity is limited to the Apple M4 Pro system and the declared workloads. Conclusion validity is strengthened by raw measurements, bootstrap intervals and negative-result reporting, but replication on additional Apple systems and a discrete CUDA platform is required before broader generalisation."
)

heading("4.8 Chapter Summary", 2)
paragraph(
    "This chapter described the implemented HTO compiler and runtime from frontend analysis through Graph IR, Kernel IR, LLVM, Metal, scheduling, residency management, concurrent execution and the diagnostic Studio. The evaluation showed that unconditional GPU execution performed poorly for many tested cases, that uncalibrated analytical scheduling could make expensive placement errors, and that calibration brought automatic policies close to the empirical oracle. Threshold achieved the best calibrated aggregate mean regret, locality-aware scheduling achieved the strongest automatic-policy worst case, and guarded-cost provided a conservative compromise. Wider DAGs benefited more consistently from concurrent execution than narrow dependency chains. These findings support the thesis's central claim that a pipeline-oriented DSL can expose enough structure for correct and measurable CPU–GPU scheduling, while also demonstrating that heterogeneous scheduling must remain legality-aware, target-calibrated and explicit about its limits."
)

# Keep the existing reference section on a fresh page.
page_break()

# Improve table text fit while respecting the source document's visual system.
for t in doc.tables:
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    if run.font.size is None or run.font.size.pt > 9:
                        run.font.size = Pt(9)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUTPUT)
print(OUTPUT)
