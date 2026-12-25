"""Build the timed C-XSC LinSolve variant from a pinned C-XSC source archive."""
import argparse
import hashlib
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ARCHIVE_HASH = "fd0d824fd94bef3aae55b95e5ef19342b653fe3ff4fb561364e942c809eb616b"
OPENBLAS_HASH = "b3e980185ab7d959c75c7f0f49b15209ec85434a09144f6cbfe3a45fa825b436"
HERE = Path(__file__).resolve().parent
FLAGS = ["-std=gnu++14", "-fopenmp", "-frounding-math", "-ffp-contract=off", "-w", "-fpermissive"]


def instrument(src, work, paired=False):
    # Only replace the inversion and the I-RA construction. Preserve refinement,
    # the inclusion iteration, return codes and the enclosure returned to the caller.
    solver = (src / "CToolbox/Modules/linsys.cpp").read_text(encoding="latin1")
    call = "  MatInv(A,R,Err);"
    if solver.count(call) != 1:
        raise ValueError("unexpected MatInv() call count")
    solver = solver.replace(call, """  Resize(R,n,n);
  double inverse_start = omp_get_wtime();
  MatInvAprx(A,R,Err);
  inverse_ms = 1000 * (omp_get_wtime() - inverse_start);""")
    begin = solver.index("  for (i = 1; i <= n; i++)", solver.index("Prepare verification step"))
    end = solver.index("  for (i = 1; i <= n; i++)", begin + 1)
    if solver[begin:end].count("accumulate(Accu,-R[i],A[Col(j)])") != 1:
        raise ValueError("unexpected certificate block")
    solver = solver[:begin] + "  certificate(R,A,C);\n" + solver[end:]
    if paired:
        # Retain both arrays for bitwise checks after LinSolve returns. Allocation
        # still occurs inside the timer, identically for the two methods.
        for before, after in [
            ("  rmatrix R;", "  rmatrix& R = active_run->inverse;"),
            ("  imatrix       C(n,n);", "  imatrix& C = active_run->bounds;\n  Resize(C,n,n);"),
            ("  certificate(R,A,C);", "  paired_certificate(R,A,C);"),
        ]:
            if solver.count(before) != 1:
                raise ValueError(f"unexpected C-XSC source near {before}")
            solver = solver.replace(before, after)
    (work / "instrumented.cpp").write_text(solver, encoding="latin1")


def openblas_library(work, inputs):
    vendor = work / "vendor"
    lib = vendor / "scipy_openblas32" / "lib"
    wheels = list(inputs.glob("scipy_openblas32-0.3.30.0.8-*x86_64.whl"))
    if wheels:
        if len(wheels) != 1 or hashlib.sha256(wheels[0].read_bytes()).hexdigest() != OPENBLAS_HASH:
            raise ValueError("expected the pinned scipy-openblas32 0.3.30.0.8 manylinux x86-64 wheel")
        # The wheel bundles both Fortran runtimes beside the OpenBLAS library.
        # Only native libraries are linked, so the offline run needs no pip.
        with zipfile.ZipFile(wheels[0]) as wheel:
            for name in wheel.namelist():
                if name.startswith("scipy_openblas32/lib/") and ".so" in name:
                    wheel.extract(name, vendor)
    elif not (lib / "libscipy_openblas.so").exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", vendor,
                        "--no-cache-dir", "scipy-openblas32==0.3.30.0.8"], check=True)
    return lib


def build(args, *, paired=False):
    work = args.workdir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != ARCHIVE_HASH:
        raise ValueError("expected the pinned C-XSC 2.5.4 archive")
    lib = openblas_library(work, args.archive.parent)
    with tarfile.open(args.archive) as archive:
        paths = ("src/", "CToolbox/Modules/", "CMakeLists.txt", "cxscconf.h.in", "README", "docu/COPYING")
        for member in archive:
            if member.name.removeprefix("cxsc-2-5-4/").startswith(paths):
                archive.extract(member, work, filter="data")
    src = work / "cxsc-2-5-4"
    build_dir = work / "build"
    cmake = src / "CMakeLists.txt"
    text = cmake.read_text().split("# build the examples")[0]
    # Link the real matrix/interval code and its runtime, omitting unused
    # complex, extended-precision and stand-alone demonstration programs.
    objects = """set(cxsc_src src/dot.cpp src/dotio.cpp src/except.cpp src/idot.cpp src/imatrix.cpp src/interval.cpp src/intmatrix.cpp src/intvector.cpp src/ioflags.cpp src/ivector.cpp src/matrix.cpp src/real.cpp src/realio.cpp src/rmatrix.cpp src/rvector.cpp)
set(ctoolbox_src CToolbox/Modules/matinv.cpp)
set(fi_lib_src src/fi_lib/q_pred.cpp src/fi_lib/q_succ.cpp)
set_source_files_properties(src/interval.cpp PROPERTIES COMPILE_FLAGS "-ffunction-sections -fdata-sections")
set_source_files_properties(src/except.cpp PROPERTIES COMPILE_FLAGS "-ffunction-sections -fdata-sections -O0")
"""
    cmake.write_text(text.replace("#Add static or shared", objects + "#Add static or shared"))
    subprocess.run(["cmake", "-S", src, "-B", build_dir, "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
                    "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED=OFF",
                    "-DCMAKE_C_FLAGS_RELEASE=-O2 -std=gnu99 -Wno-error=implicit-function-declaration "
                    "-Wno-error=incompatible-pointer-types -w -fcommon",
                    "-DCMAKE_CXX_FLAGS_RELEASE=" + " ".join(FLAGS)], check=True)
    subprocess.run(["cmake", "--build", build_dir, "--target", "cxsc", "-j", str(args.jobs)], check=True)
    instrument(src, work, paired)
    includes = [work, build_dir, src / "src", src / "src/fi_lib", src / "src/rts",
                src / "src/asm", src / "CToolbox/Modules"]
    extra = ["-DPAIRED_SOLVE", f"-L{work}", "-ldirected", "-Wl,-rpath,$ORIGIN"] if paired else []
    subprocess.run(["g++", "-O3", *FLAGS, "-DCXSC_USE_LAPACK",
                    "-Ddgetrf_=scipy_dgetrf_", "-Ddgetri_=scipy_dgetri_",
                    *[f"-I{p}" for p in includes], HERE / "compare.cpp", build_dir / "libcxsc.a",
                    f"-L{lib}", "-Wl,-rpath,$ORIGIN/vendor/scipy_openblas32/lib", "-Wl,--gc-sections",
                    "-lscipy_openblas", *extra, "-o", work / ("paired" if paired else "compare")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("workdir", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    options = parser.parse_args()
    if options.jobs < 1:
        parser.error("positive jobs required")
    build(options)
