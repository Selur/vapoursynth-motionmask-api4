project('MotionMask', 'cpp',
        version: '2.1.0',
        default_options: ['cpp_std=c++14', 'buildtype=release'],
        meson_version: '>=0.51')


cxx = meson.get_compiler('cpp')

is_msvc = cxx.get_id() == 'msvc'


warnings = []

if not is_msvc
  warnings += [
    '-Wall',
    '-Wextra',
    '-Wshadow',
  ]
endif

cflags = [
  warnings,
]

ldflags = [
]


host_cpu_family = host_machine.cpu_family()

if host_cpu_family.startswith('x86')
  cflags += '-DMOTIONMASK_X86=1'
  if not is_msvc
    cflags += ['-mfpmath=sse', '-msse2']
  endif
endif


host_system = host_machine.system()

if host_system == 'windows' or host_system == 'cygwin'
  if host_cpu_family == 'x86' and not is_msvc
    cflags += '-mstackrealign'
    ldflags += '-Wl,--kill-at'
  endif
endif


sources = [
  'src/MotionMask.cpp',
]

kernel_sources = [
  'src/cpu.cpp',
  'src/kernels_c.cpp',
]

# The AVX2 kernels need their own compiler flags; the instruction set is selected at runtime (cpu.cpp).
simd_libs = []

if host_cpu_family.startswith('x86')
  kernel_sources += 'src/kernels_sse2.cpp'
  simd_libs += static_library('kernels_avx2',
                              'src/kernels_avx2.cpp',
                              cpp_args: cflags + (is_msvc ? ['/arch:AVX2'] : ['-mavx2']),
                              gnu_symbol_visibility: 'hidden',
                              pic: true)
elif host_cpu_family == 'aarch64'
  cflags += '-DMOTIONMASK_NEON=1'
  kernel_sources += 'src/kernels_neon.cpp'
endif

# Prefer system VapourSynth headers, fall back to the vendored API 4 headers.
system_vs_dep = dependency('vapoursynth', version: '>=55', required: false)
if system_vs_dep.found()
  vapoursynth_dep = system_vs_dep.partial_dependency(includes: true, compile_args: true)
else
  vapoursynth_dep = declare_dependency(include_directories: include_directories('include/vapoursynth'))
endif

deps = [
  vapoursynth_dep,
]

# VapourSynth only autoloads *.dylib on macOS, while Meson defaults to *.so for modules.
suffix = host_system == 'darwin' ? 'dylib' : []

if get_option('python_package')
  # Same layout as the VapourSynth PyPI package autoloads from: site-packages/vapoursynth/plugins
  py = import('python').find_installation(pure: false)
  install_dir = join_paths(py.get_install_dir(), 'vapoursynth', 'plugins')
else
  install_dir = join_paths(get_option('prefix'), get_option('libdir'))
endif

shared_module('motionmask',
              sources + kernel_sources,
              dependencies: deps,
              link_with: simd_libs,
              link_args: ldflags,
              gnu_symbol_visibility: 'hidden',
              cpp_args: cflags,
              name_suffix: suffix,
              install: true,
              install_dir: install_dir)

# SIMD kernels against the C++ ones: meson test -C build
kernel_test = executable('kernel_test',
                         ['test/kernel_test.cpp'] + kernel_sources,
                         link_with: simd_libs,
                         cpp_args: cflags,
                         build_by_default: false)
test('kernels', kernel_test)
