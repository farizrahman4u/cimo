"""WGSL code generation for cimo.gpu: QBE IR (after the target-independent passes, before any machine lowering) to one
WGSL compute shader per kernel, which a WebGPU implementation compiles (a browser, or wgpu natively).

- Memory is 32-bit words. Each pointer parameter of a kernel is a storage buffer `array<u32>`; the frame (local arrays
  and structs), the module's constant data and its __gpu_shared memory are arrays of u32 too. An address is a byte
  offset from one of those, and which one is a static property of every temporary of class l (bases()): a load or store
  through an address whose base can't be told is a compile error. float goes through bitcast.
- WGSL has no 64-bit integers and no double. Class l is kept as its low 32 bits, which is all an address needs; a use
  that needs the other 32 (a comparison, a division, a store) is accepted only where they are known to be the sign or
  zero extension, and is a compile error otherwise. Class d is a compile error. Nothing is narrowed silently.
- Control flow is structured as in cimo.backend.wasm.emit (Ramsey, "Beyond Relooper"), into a tree of blocks, loops and
  ifs with branches to enclosing labels, with one change: what leaves a loop is placed after it, not inside it. WGSL
  has `loop`, `break` and `continue` but no labels, so a block that needs a `break` becomes a `loop` that runs once,
  and a branch across more than one of them sets a variable that each level tests as it is left (lower()).
- Kernels (__gpu_kernel) are entry points, one module each: `main`, with its scalar parameters in a uniform struct and
  the block size as the overrides BX, BY, BZ. Other functions are WGSL functions (most are inlined before this).
"""

import math
import re

from ....backend import defs as D
from ....backend.defs import (R, RTmp, RCon, RInt, RType, Kw, Kl, Ks, Kd, CAddr, rtype, rval, rsval, s32, s64, bitsf)
from ....backend.util import str_
from ....backend import parse as _parse
from ....backend.cfg import fillcfg, filldom
from ..ptx.emit import fltbits, _VLOAD, _VSTORE


class WgslError(D.BackendError):
    pass


# what a class l value is an address into (bases()): N a number, X not known; else 'F' the frame, 'D' constant data,
# 'S' shared memory, ('P', n) the kernel's pointer parameter n
N, X = 'N', 'X'
_NONE = frozenset()

# integer comparisons in QBE order: eq ne sge sgt sle slt uge ugt ule ult
_ICMP = ('==', '!=', '>=', '>', '<=', '<', '>=', '>', '<=', '<')
# float comparisons in QBE order: eq ge gt le lt ne (o and uo are special)
_FCMP = ('==', '>=', '>', '<=', '<', '!=')
_BIN = {D.Oadd: '+', D.Osub: '-', D.Omul: '*', D.Odiv: '/', D.Orem: '%', D.Oand: '&', D.Oor: '|', D.Oxor: '^'}
_UNF = {D.Ofsqrt: 'sqrt', D.Ofabs: 'abs', D.Offloor: 'floor', D.Ofceil: 'ceil', D.Oftrunc: 'trunc',
        D.Ofrint: 'round', D.Ofnearbyint: 'round'}  # WGSL's round: ties to even
# C's float math as WGSL builtins ({n}: argument n)
_MATH = {
    'sinf': 'sin({0})', 'cosf': 'cos({0})', 'tanf': 'tan({0})', 'asinf': 'asin({0})', 'acosf': 'acos({0})',
    'atanf': 'atan({0})', 'atan2f': 'atan2({0}, {1})', 'sinhf': 'sinh({0})', 'coshf': 'cosh({0})',
    'tanhf': 'tanh({0})', 'asinhf': 'asinh({0})', 'acoshf': 'acosh({0})', 'atanhf': 'atanh({0})',
    'expf': 'exp({0})', 'exp2f': 'exp2({0})', 'logf': 'log({0})', 'log2f': 'log2({0})',
    'log10f': '(log({0}) * 0.4342944819032518f)', 'powf': 'pow({0}, {1})', 'sqrtf': 'sqrt({0})',
    'fabsf': 'abs({0})', 'floorf': 'floor({0})', 'ceilf': 'ceil({0})', 'truncf': 'trunc({0})',
    'rintf': 'round({0})', 'nearbyintf': 'round({0})', 'fminf': 'min({0}, {1})', 'fmaxf': 'max({0}, {1})',
    'fmodf': '({0} % {1})', 'fmaf': 'fma({0}, {1}, {2})', 'fdimf': 'max({0} - {1}, 0.0f)',
    'hypotf': 'length(vec2<f32>({0}, {1}))', 'cbrtf': '(sign({0}) * pow(abs({0}), 0.3333333432674408f))',
    'copysignf': 'bitcast<f32>((bitcast<u32>({0}) & 2147483647u) | (bitcast<u32>({1}) & 2147483648u))',
}
# gpuid N (cimo/gpu.h): the builtin read, in an entry point and elsewhere (copies the entry point makes)
_GPUID = {0: 'lid.x', 1: 'lid.y', 2: 'lid.z', 4: 'BX', 5: 'BY', 6: 'BZ', 8: 'wid.x', 9: 'wid.y', 10: 'wid.z',
          12: 'nwg.x', 13: 'nwg.y', 14: 'nwg.z'}
# the texture types of <cimo/gpu.h>, by struct tag: ('texture', channel type, dimension) or ('storage', format)
TEXTURES = {}
for _c, _p in (('f', ''), ('u', 'u'), ('i', 'i')):
    TEXTURES['__cimo_gpu_%stexture2d' % _p] = ('texture', _c, '2d')
    TEXTURES['__cimo_gpu_%stexture2d_array' % _p] = ('texture', _c, '2d_array')
# the storage texture formats: format -> the channel type its texels are written with
STORAGE = {'rgba8unorm': 'f', 'rgba8snorm': 'f', 'rgba16float': 'f', 'r32float': 'f', 'rgba32float': 'f',
           'r32uint': 'u', 'rgba32uint': 'u', 'r32sint': 'i'}
for _f in STORAGE:
    TEXTURES['__cimo_gpu_storage2d_' + _f] = ('storage', _f)
_WTYPE = {'f': 'f32', 'u': 'u32', 'i': 'i32'}
_VSCRATCH = {'f': 'xv0', 'u': 'xu0', 'i': 'xn0'}
# the texture functions of <cimo/gpu.h> (__cimo_gpu_tex_NAME): NAME -> (what it is called in C, channel type)
_TEXOPS = {'sample': ('gpu_sample', 'f'), 'load': ('gpu_load', 'f'), 'loadu': ('gpu_load', 'u'),
           'loadi': ('gpu_load', 'i'), 'store': ('gpu_store', 'f'), 'storeu': ('gpu_store', 'u'),
           'storei': ('gpu_store', 'i'), 'query': ('gpu_texture_width', None)}
for _o in ('sample', 'load', 'loadu', 'loadi'):  # gpu_sample_layer(), gpu_load_layer(): of an array texture
    _TEXOPS[_o + '_layer'] = (_TEXOPS[_o][0] + '_layer', _TEXOPS[_o][1])
_DOUBLE = 'double is not available in WGSL: use float (1.0f, sinf, a float parameter); nothing is narrowed for you'
_WIDE = '64-bit integers are not available in WGSL: use int or unsigned'
_NOTMEM = ('a texture used as memory or as a number: a texture is read with gpu_sample() or gpu_load(), written with '
           'gpu_store(), and passed only as itself (not stored, offset, or chosen between)')


def mangle(name):
    """A WGSL identifier part for an IR name ('.' of local statics is not allowed)."""
    return re.sub(r'[^A-Za-z0-9_]', lambda m: '_%02x_' % ord(m.group()), name)


def symname(sym):
    s = str_(sym.id)
    return s[1:-1] if s.startswith('"') else s


def ilit(v):
    """An i32 literal."""
    v = s32(v)
    if v == -0x80000000:
        return '(-2147483647 - 1)'
    return str(v) if v >= 0 else '(%d)' % v


def ulit(v):
    return '%du' % (v & 0xffffffff)


def flit(bits):
    """An f32 literal for the bits, or None (an infinity or a NaN: WGSL has no literal for them)."""
    f = bitsf(bits & 0xffffffff)
    if f != f or math.isinf(f):
        return None
    s = repr(f)  # the shortest decimal that reads back as this double, which is the float exactly
    if 'e' not in s and '.' not in s:
        s += '.0'
    s += 'f'
    return '(%s)' % s if s[0] == '-' else s


class _Label:
    """The end of a block (a forward branch's target) or a loop (its head, for `continue`)."""
    __slots__ = ('kind', 'blk', 'id', 'mat', 'thru')

    def __init__(self, kind, blk, n):
        self.kind, self.blk, self.id = kind, blk, n
        self.mat = kind == 'loop'  # written as a WGSL loop; a block only when something must `break` out of it
        self.thru = set()  # labels that branches setting `br` leave through this one for


class Func:
    """One function's WGSL, and what the module needs to know to place it."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Gen:
    def __init__(self, fn, mod):
        self.fn, self.mod = fn, mod
        self.fname = fn.name
        self.name = mangle(fn.name)
        self.entry = mod.iskernel(fn.name)
        self.decl = {}  # variable -> WGSL type
        self.calls = set()
        self.datarefs, self.sharedrefs = set(), set()
        self.written = set()  # pointer parameters stored through
        self.sampled = set()  # texture parameters sampled (which need their sampler)
        self.specials = {}  # bits of an infinity or a NaN -> its variable
        self.useflag = self.useframe = self.usegid = False
        self.nlabel = 0
        self.hoisted = set()
        self.looplab, self.blocklab = {}, {}
        self.selc = self.fmaadd = self.blit = None

    def err(self, msg):
        return WgslError('%s: %s' % (self.fname, msg))

    # ---- values

    def tmp(self, r):
        n = rval(r)
        k = self.fn.tmp[n].cls
        if k == Kd:
            raise self.err(_DOUBLE)
        name = 't%d' % n
        self.decl[name] = 'f32' if k == Ks else 'i32'
        return name

    def kof(self, r):
        """A constant address as (base, symbol, offset), a constant number as (N, None, value), else None."""
        t = rtype(r)
        if t == RTmp:
            return self.kaddr.get(rval(r))
        if t == RCon:
            c = self.fn.con[rval(r)]
            if c.type == CAddr:
                name = symname(c.sym)
                return ('S' if self.mod.isshared(name) else 'D', name, s64(c.i))
            if c.type == D.CBits and not c.flt:
                return (N, None, s64(c.i))
            return None
        if t == RInt:
            return (N, None, rsval(r))
        return None

    def kint(self, ka):
        """The constant address as a number, when its base starts at zero (a buffer, the kernel's own frame)."""
        base, sym, off = ka
        if isinstance(base, tuple) and base[0] == 'T':
            raise self.err(_NOTMEM)
        if isinstance(base, tuple) or (base == 'F' and self.entry) or base == N:
            return off
        return None

    def kexpr(self, ka):
        base, sym, off = ka
        v = self.kint(ka)
        if v is not None:
            if base == 'F':
                self.useframe = True
            return ilit(v)
        if base == 'F':
            self.useframe = True
            root = 'FB_%s' % self.name
        elif base == 'D':
            self.datarefs.add(sym)
            root = 'DO_%s' % mangle(sym)
        else:
            self.sharedrefs.add(sym)
            root = 'SO_%s' % mangle(sym)
        return root if not off else '(%s + %s)' % (root, ilit(off))

    def val(self, r, k):
        """The operand as an expression of class k: i32 for w and l, f32 for s."""
        if k == Kd:
            raise self.err(_DOUBLE)
        t = rtype(r)
        if t == RTmp:
            n = rval(r)
            tk = self.fn.tmp[n].cls
            if tk == Kd:
                raise self.err(_DOUBLE)
            if (tk == Ks) != (k == Ks):
                raise self.err('wgsl: class mismatch for %%%s' % self.fn.tmp[n].name)
            ka = self.kaddr.get(n)
            if ka is not None:
                return self.kexpr(ka)
            return self.tmp(r)
        if t == RCon:
            c = self.fn.con[rval(r)]
            if c.type == CAddr:
                return self.kexpr(self.kof(r))
            if c.type != D.CBits:
                return '0.0f' if k == Ks else '0'
            if k == Ks:
                bits = fltbits(c, Ks)
                return flit(bits) or self.special(bits)
            return ilit(c.i)
        if t == RInt:
            return ilit(rsval(r))
        raise self.err('wgsl: unexpected operand')

    def uval(self, r):
        """The operand (class w or l) as a u32 expression."""
        ka = self.kof(r)
        if ka is not None:
            v = self.kint(ka)
            if v is not None:
                if ka[0] == 'F':
                    self.useframe = True
                return ulit(v)
        return 'bitcast<u32>(%s)' % self.val(r, Kw)

    def isconst(self, r):
        return rtype(r) in (RCon, RInt)

    def special(self, bits):
        v = self.specials.get(bits)
        if v is None:
            v = self.specials[bits] = 'nf%d' % len(self.specials)
        return 'bitcast<f32>(%s)' % v

    def scratch(self, k, n=0):
        name = ('xf%d' if k == Ks else 'xi%d') % n
        self.decl[name] = 'f32' if k == Ks else 'i32'
        return name

    def operands(self, i, k, out):
        """Both operands of a binary operation; one goes through a variable when both are constants, since WGSL
        evaluates a constant expression itself and rejects one that overflows."""
        a, b = self.val(i.arg[0], k), self.val(i.arg[1], k)
        if self.isconst(i.arg[0]) and self.isconst(i.arg[1]):
            x = self.scratch(k)
            out.append('%s = %s;' % (x, a))
            a = x
        return a, b

    # ---- what an address points into

    def baseof(self, r):
        t = rtype(r)
        if t == RTmp:
            return self.base.get(rval(r))
        ka = self.kof(r)
        return ka[0] if ka is not None else N

    def bases(self):
        """The base of every temporary of class l, to a fixed point over the phis."""
        fn = self.fn
        sp = {n: ka[0] for n, ka in self.kaddr.items()}

        def of(r):
            if rtype(r) == RTmp:
                return sp.get(rval(r)) if fn.tmp[rval(r)].cls == Kl else N
            ka = self.kof(r)
            return ka[0] if ka is not None else N

        def meet(a, b):
            if a is None:
                return b
            if b is None:
                return a
            return a if a == b else X

        changed = True
        while changed:
            changed = False
            for b in fn.rpo[:fn.nblk]:
                p = b.phi
                while p:
                    if p.cls == Kl:
                        v = None
                        for a in p.arg[:p.narg]:
                            v = meet(v, of(a))
                        if v is not None and sp.get(rval(p.to)) != v:
                            sp[rval(p.to)] = v
                            changed = True
                    p = p.link
                for i in b.ins[:b.nins]:
                    if rtype(i.to) != RTmp or i.cls != Kl or rval(i.to) in self.kaddr:
                        continue
                    o = i.op
                    a0, a1 = i.arg
                    if o == D.Opar:
                        v = X if self.entry else 'F'  # a kernel's pointers are in kaddr: this is a 64-bit number
                    elif o == D.Oparc:
                        v = 'F'
                    elif o == D.Ocopy:
                        v = of(a0)
                    elif o == D.Oadd:
                        x, y = of(a0), of(a1)
                        v = None if x is None or y is None else y if x == N else x if y == N else X
                    elif o == D.Osub:
                        x, y = of(a0), of(a1)
                        v = None if x is None or y is None else x if y == N else N if x == y and x != X else X
                    elif o in (D.Omul, D.Oshl, D.Oand, D.Oor, D.Oxor):
                        x, y = of(a0), of(a1)
                        v = None if x is None or y is None else N if x == N and y == N else X
                    elif o == D.Oneg:
                        x = of(a0)
                        v = None if x is None else N if x == N else X
                    elif o == D.Osel1:
                        v = meet(of(a0), of(a1))
                    elif D.isext(o) or o in (D.Oloadsw, D.Oloaduw, D.Oloadsb, D.Oloadub, D.Oloadsh, D.Oloaduh,
                                             D.Ostosi, D.Ostoui):
                        v = N
                    else:
                        v = X
                    if v is not None and sp.get(rval(i.to)) != v:
                        sp[rval(i.to)] = v
                        changed = True
        return sp

    def flavor(self, r, seen=None):
        """What the low 32 bits of a class l value say about the rest: 'S' it is their sign extension, 'Z' their zero
        extension, both, or neither ('')."""
        t = rtype(r)
        if t in (RInt, RCon):
            ka = self.kof(r)
            if ka is None or ka[0] != N:
                return ''
            v = ka[2]
            return 'SZ' if 0 <= v < 1 << 31 else 'S' if -(1 << 31) <= v < 0 else 'Z' if v < 1 << 32 else ''
        n = rval(r)
        if self.fn.tmp[n].cls != Kl:
            return ''
        seen = seen or set()
        if n in seen:
            return 'SZ'
        seen.add(n)
        p = self.phis.get(n)
        if p is not None:
            f = set('SZ')
            for a in p.arg[:p.narg]:
                f &= set(self.flavor(a, seen))
            return ''.join(sorted(f))
        d = self.defs.get(n)
        if d is None:
            return ''
        o = d.op
        if o in (D.Oextsw, D.Oextsb, D.Oextsh, D.Oloadsw, D.Oloadsb, D.Oloadsh):
            return 'S'
        if o in (D.Oextuw, D.Oloaduw):
            return 'Z'
        if o in (D.Oextub, D.Oextuh, D.Oloadub, D.Oloaduh):
            return 'SZ'
        if o == D.Ocopy:
            return self.flavor(d.arg[0], seen)
        if o == D.Osel1:
            return ''.join(sorted(set(self.flavor(d.arg[0], seen)) & set(self.flavor(d.arg[1], seen))))
        if D.Ocmpw <= o <= D.Ocmpd1:
            return 'SZ'
        return ''

    def mem(self, r):
        """(array, base) of the memory the address r points into."""
        b = self.baseof(r)
        if b is None or b in (N, X):
            raise self.err('an address that cannot be traced to one buffer: in WGSL every load and store names its '
                           'buffer, so a pointer must come from one pointer parameter, local array or global '
                           '(not from memory, a 64-bit integer, or a choice between two of them)')
        if b == 'F':
            self.useframe = True
            return 'F', b
        if b == 'D':
            return 'DATA', b
        if b == 'S':
            return 'SH', b
        if b[0] == 'T':
            raise self.err(_NOTMEM)
        return 'm%d' % b[1], b

    def addr(self, r):
        """A byte address as a number when it is a constant, else as a u32 expression."""
        ka = self.kof(r)
        if ka is not None and ka[0] != N:
            v = self.kint(ka)
            if v is not None:
                return v & 0xffffffff
            return 'bitcast<u32>(%s)' % self.kexpr(ka)
        return self.uval(r)

    @staticmethod
    def word(arr, a, delta=0):
        if isinstance(a, int):
            return '%s[%du]' % (arr, ((a + delta) & 0xffffffff) >> 2)
        if delta:
            return '%s[(%s + %du) >> 2u]' % (arr, a, delta)
        return '%s[%s >> 2u]' % (arr, a)

    @staticmethod
    def bitpos(a, mask):
        if isinstance(a, int):
            return '%du' % ((a & mask) * 8)
        return '((%s & %du) * 8u)' % (a, mask)

    # ---- function

    def run(self):
        fn = self.fn
        fillcfg(fn)
        filldom(fn)
        self.check_reducible()
        if fn.vararg:
            raise self.err('variadic functions are not supported in GPU code')
        ret = _parse.retcls.get(fn.name, _parse.K0)
        self.sret = ret == _parse.Kc
        self.retk = None if ret in (_parse.K0, _parse.Kc) else (Kw if ret >= _parse.Ksb else ret)
        if self.entry and (self.retk is not None or self.sret):
            raise self.err('a GPU kernel must return void')
        if self.retk == Kd:
            raise self.err(_DOUBLE)
        if self.retk == Kl:
            raise self.err('a function that returns a pointer or a 64-bit integer was not inlined; ' + _WIDE)
        self.scan()
        self.base = self.bases()
        lines = self.prologue()
        ast = self.tree(fn.start)
        while True:  # the blocks that need a `break`, and so are written as loops
            self.need = []
            self.lower(ast, _NONE, [], None)
            if not self.need:
                break
            for lab in self.need:
                lab.mat = True
        self.lower(ast, _NONE, [], lines)
        if self.retk is not None and not (lines and lines[-1].startswith('return')):
            lines.append('return %s;' % ('0.0f' if self.retk == Ks else '0'))
        head = []
        if self.useflag:
            head.append('var br: i32 = 0;')
        for bits, v in sorted(self.specials.items(), key=lambda x: x[1]):
            head.append('var %s: u32 = %s;' % (v, ulit(bits)))
        for v in sorted(self.decl, key=lambda s: (s[0], int(s[2:] if s[0] == 'x' else s[1:]))):
            head.append('var %s: %s;' % (v, self.decl[v]))
        return Func(fname=self.fname, name=self.name, entry=self.entry, lines=head + lines, calls=self.calls,
                    frame=self.frame if self.useframe else 0, datarefs=self.datarefs, sharedrefs=self.sharedrefs,
                    params=self.params, sig=self.sig, written=self.written, sampled=self.sampled, usegid=self.usegid,
                    rettype=None if self.retk is None else 'f32' if self.retk == Ks else 'i32')

    def check_reducible(self):
        for b in self.fn.rpo[:self.fn.nblk]:
            for s in (b.s1, b.s2):
                if s is not None and s.id <= b.id:
                    d = b
                    while d is not None and d is not s:
                        d = d.idom
                    if d is None:
                        raise self.err('irreducible control flow (a goto into a loop) is not supported in WGSL')

    def scan(self):
        """Definitions, the frame (static allocas, copies of struct arguments and results), and the addresses that
        are constants: a local array's, a global's, a kernel's pointer parameter's, and those plus a constant."""
        fn = self.fn
        self.defs, self.phis, self.kaddr = {}, {}, {}
        self.slots, self.areas, self.parcopies = {}, {}, {}
        ptrpar = (self.mod.pointer_params(fn.name) or []) if self.entry else []
        self.texpar = self.mod.texture_params(fn.name) if self.entry else {}
        off = 0

        def take(size, align):
            nonlocal off
            off = (off + align - 1) & -align
            o = off
            off += (size + 3) & -4
            return o

        vla = self.err('variable-length arrays and alloca are not supported in GPU code')
        for b in fn.rpo[:fn.nblk]:
            p = b.phi
            while p:
                self.phis[rval(p.to)] = p
                p = p.link
            args = []
            npar = 0
            for i in b.ins[:b.nins]:
                o = i.op
                to = rval(i.to) if rtype(i.to) == RTmp else None
                if to is not None:
                    self.defs[to] = i
                if o in (D.Ogetsp, D.Osetsp):
                    raise vla
                if D.ispar(o):
                    idx = npar
                    npar += 1
                    if self.entry and o == D.Oparc:
                        t = D.typ[rval(i.arg[0])]
                        self.parcopies[id(i)] = c = take(t.size, max(1 << t.align, 4))
                        self.kaddr[to] = ('F', None, c)
                    elif self.entry and o == D.Opar and i.cls == Kl and idx in self.texpar:
                        self.kaddr[to] = (('T', idx), None, 0)
                    elif self.entry and o == D.Opar and i.cls == Kl and idx < len(ptrpar) and ptrpar[idx]:
                        self.kaddr[to] = (('P', idx), None, 0)
                elif D.isalloc(o):
                    if b is not fn.start or rtype(i.arg[0]) != RCon or fn.con[rval(i.arg[0])].type == CAddr:
                        raise vla
                    self.kaddr[to] = ('F', None, take(max(fn.con[rval(i.arg[0])].i, 0), max(4 << (o - D.Oalloc4), 4)))
                elif D.isarg(o):
                    args.append(i)
                elif o == D.Ocall:
                    area = {'copies': []}
                    for a in args:
                        if a.op == D.Oargc:
                            t = D.typ[rval(a.arg[0])]
                            area['copies'].append(take(t.size, max(1 << t.align, 4)))
                    if rtype(i.arg[1]) == RType:
                        t = D.typ[rval(i.arg[1])]
                        area['sret'] = take(t.size, max(1 << t.align, 4))
                        if to is not None:
                            self.kaddr[to] = ('F', None, area['sret'])
                    self.areas[id(i)] = area
                    args = []
                elif o in (D.Oadd, D.Osub) and i.cls == Kl and to is not None:
                    x, y = self.kof(i.arg[0]), self.kof(i.arg[1])
                    if x is not None and y is not None:
                        if o == D.Oadd and x[0] == N and y[0] != N:
                            x, y = y, x
                        if x[0] != N and y[0] == N:
                            self.kaddr[to] = (x[0], x[1], x[2] + (y[2] if o == D.Oadd else -y[2]))
                elif o == D.Ocopy and i.cls == Kl and to is not None:
                    x = self.kof(i.arg[0])
                    if x is not None and x[0] != N:
                        self.kaddr[to] = x
        self.frame = (off + 15) & -16

    def prologue(self):
        """The parameters: a kernel's scalars from the uniform struct U (its pointers are buffers); another
        function's from its WGSL parameters."""
        fn = self.fn
        out = []
        self.params, self.sig = [], []
        if self.sret:
            self.sig.append(('sret', 'i32'))
        np = 0
        for i in fn.start.ins[:fn.start.nins]:
            if not D.ispar(i.op):
                continue
            idx = np
            np += 1
            if i.op == D.Opare:
                raise self.err('env parameters are not supported in GPU code')
            if i.cls == Kd and i.op == D.Opar:
                raise self.err(_DOUBLE)
            if not self.entry:
                ty = 'f32' if i.op == D.Opar and i.cls == Ks else 'i32'
                self.sig.append(('p%d' % idx, ty))
                out.append('%s = p%d;' % (self.tmp(i.to), idx))
            elif i.op == D.Oparc:
                t = D.typ[rval(i.arg[0])]
                self.params.append(('struct', t.size))
                self.useframe = True
                for j in range((t.size + 3) // 4):
                    out.append('%s = U.p%d_%d;' % (self.word('F', self.parcopies[id(i)], 4 * j), idx, j))
            elif i.cls == Kl and idx in self.texpar:
                if self.texpar[idx] is None:
                    raise self.err('parameter %d is a pointer to a __cimo_gpu_ struct that is not a texture type of '
                                   '<cimo/gpu.h>' % (idx + 1))
                self.params.append(self.texpar[idx])
            elif i.cls == Kl:
                if rval(i.to) not in self.kaddr:
                    raise self.err('parameter %d is a 64-bit integer; %s' % (idx + 1, _WIDE))
                self.params.append('p')
            else:
                self.params.append('s' if i.cls == Ks else 'w')
                out.append('%s = U.p%d;' % (self.tmp(i.to), idx))
        return out

    # ---- structure (Ramsey's algorithm; what leaves a loop goes after it)

    def merge(self, b):
        return sum(1 for p in b.pred[:b.npred] if p.id < b.id) >= 2

    def loopbody(self, x):
        body = {x.id}
        stack = [p for p in x.pred[:x.npred] if p.id >= x.id]
        while stack:
            n = stack.pop()
            if n.id not in body:
                body.add(n.id)
                stack.extend(n.pred[:n.npred])
        return body

    @staticmethod
    def trivial(b):
        return (b.jmp.type == D.Jjmp or D.isret(b.jmp.type)) and \
            not any(i.op not in (D.Onop, D.Odbgloc) for i in b.ins[:b.nins])

    def label(self, kind, b):
        self.nlabel += 1
        return _Label(kind, b, self.nlabel)

    def tree(self, x):
        kids = []
        c = x.dom
        while c is not None:
            if c.id not in self.hoisted:
                kids.append(c)
            c = c.dlink
        if any(p.id >= x.id for p in x.pred[:x.npred]):  # a loop header
            body = self.loopbody(x)
            fn = self.fn
            # what leaves the loop goes after it; but a block that only forwards (a `break`'s phi copies) or only
            # returns stays at its branch when one branch alone reaches it, so the others need not step over it
            outs = [e for e in fn.rpo[:fn.nblk] if e.id not in body and e.idom is not None and e.idom.id in body
                    and e.id not in self.hoisted and (self.merge(e) or not self.trivial(e))]
            self.hoisted.update(e.id for e in outs)
            ins = [c for c in kids if c.id in body and self.merge(c)]
            lab = self.looplab[x.id] = self.label('loop', x)
            return self.after(sorted(outs, key=lambda b: -b.id),
                              lambda: [('loop', lab, self.after(sorted(ins, key=lambda b: -b.id),
                                                               lambda: self.node(x)))])
        return self.after(sorted((c for c in kids if self.merge(c)), key=lambda b: -b.id), lambda: self.node(x))

    def after(self, ys, inner):
        """inner()'s code inside one block per node of ys, each block followed by its node's code."""
        if not ys:
            return inner()
        y = ys[0]
        lab = self.blocklab[y.id] = self.label('block', y)
        body = self.after(ys[1:], inner)
        return [('block', lab, body)] + self.tree(y)

    def node(self, x):
        out = [('code', x)]
        j = x.jmp
        if j.type == D.Jjmp or (j.type == D.Jjnz and x.s1 is x.s2):
            return out + self.branch(x, x.s1)
        if j.type == D.Jjnz:
            return out + [('if', j.arg, self.branch(x, x.s1), self.branch(x, x.s2))]
        if D.isret(j.type):
            return out + [('ret', j)]
        if j.type == D.Jhlt:
            return out + [('ret', None)]
        raise self.err('wgsl: unexpected jump %s' % D.jtoa[j.type])

    def branch(self, x, y):
        out = [('phi', x, y)] if self.hasphi(y, x) else []
        if y.id <= x.id:
            lab = self.looplab.get(y.id)
            if lab is None:
                raise self.err('wgsl: no loop for a backward branch (internal error)')
            return out + [('br', lab)]
        lab = self.blocklab.get(y.id)
        if lab is not None:
            return out + [('br', lab)]
        return out + self.tree(y)

    def hasphi(self, y, x):
        p = y.phi
        while p:
            for a, b in zip(p.arg[:p.narg], p.blk[:p.narg]):
                if b is x and a != p.to:
                    return True
            p = p.link
        return False

    # ---- the tree as WGSL

    def lower(self, stmts, fall, ms, out):
        """stmts as WGSL lines appended to out (None: only find the blocks that need a `break`, self.need).
        fall: the labels reached by running off the end of stmts. ms: the enclosing WGSL loops, innermost last, as
        (label, labels reached by running on after it)."""
        emit = out is not None
        last = len(stmts) - 1
        for idx, s in enumerate(stmts):
            f = fall if idx == last else _NONE
            kind = s[0]
            if kind == 'code':
                if emit:
                    self.body(s[1], out)
            elif kind == 'phi':
                if emit:
                    self.phicopies(s[1], s[2], out)
            elif kind == 'if':
                a, b = ([], []) if emit else (None, None)
                self.lower(s[2], f, ms, a)
                self.lower(s[3], f, ms, b)
                if emit:
                    self.ifelse(s[1], a, b, out)
            elif kind == 'br':
                self.jump(s[1], f, ms, out)
            elif kind == 'ret':
                if emit:
                    self.ret(s[1], out)
            else:
                lab = s[1]
                if kind == 'block' and not lab.mat:
                    self.lower(s[2], f | {lab}, ms, out)
                    continue
                sub = [] if emit else None
                self.lower(s[2], (f | {lab}) if kind == 'block' else frozenset((lab,)), ms + [(lab, f)], sub)
                if emit:
                    out.append('loop {')
                    out.extend(sub)
                    if kind == 'block' and not (sub and sub[-1].split(' ')[0].rstrip(';') in
                                                ('return', 'break', 'continue')):
                        out.append('break;')
                    out.append('}')
                    self.leaving(lab, f, ms, out)

    def jump(self, t, f, ms, out):
        """A branch to label t: nothing when running on gets there, a `break` or `continue` when the innermost WGSL
        loop is the way, else the label's number in `br` and a `break`, for the levels above to act on."""
        if t in f:
            return
        if ms:
            m, after = ms[-1]
            if m is t:
                if out is not None:
                    out.append('continue;' if t.kind == 'loop' else 'break;')
                return
            if t in after:
                if out is not None:
                    out.append('break;')
                return
        if not t.mat:
            self.need.append(t)
            return
        if out is not None:
            self.useflag = True
            out.append('br = %d;' % t.id)
            out.append('break;')
            for m, _ in reversed(ms):
                if m is t:
                    break
                m.thru.add(t)

    def leaving(self, c, f, ms, out):
        """After the WGSL loop of label c: where a branch that left through it with `br` set goes on to."""
        if not c.thru:
            return
        q = ms[-1][0] if ms else None
        arms = []
        here = sorted((t for t in c.thru if t in f), key=lambda t: t.id)
        if here:
            arms.append((' || '.join('br == %d' % t.id for t in here), ['br = 0;']))
        if q is not None and q in c.thru and q not in f:
            arms.append(('br == %d' % q.id, ['br = 0;', 'continue;' if q.kind == 'loop' else 'break;']))
        if any(t not in f and t is not q for t in c.thru):
            arms.append((None, ['break;']))
        out.append('if (br != 0) {')
        if len(arms) == 1:
            out.extend(arms[0][1])
        else:
            for n, (cond, lines) in enumerate(arms):
                if n == 0:
                    out.append('if (%s) {' % cond)
                elif n == len(arms) - 1:
                    out.append('} else {')
                else:
                    out.append('} else if (%s) {' % cond)
                out.extend(lines)
            out.append('}')
        out.append('}')

    def ifelse(self, r, a, b, out):
        if not a and not b:
            return
        if rtype(r) == RTmp and self.fn.tmp[rval(r)].cls == Kl and not self.flavor(r):
            raise self.err('a test of a pointer or a 64-bit integer; ' + _WIDE)
        c = self.val(r, Kw)
        if a:
            out.append('if (%s != 0) {' % c)
            out.extend(a)
            if b:
                out.append('} else {')
                out.extend(b)
        else:
            out.append('if (%s == 0) {' % c)
            out.extend(b)
        out.append('}')

    def phicopies(self, x, y, out):
        moves = []
        p = y.phi
        while p:
            for a, b in zip(p.arg[:p.narg], p.blk[:p.narg]):
                if b is x:
                    if a != p.to:
                        moves.append((p.to, a, p.cls))
                    break
            p = p.link
        dests = {rval(to) for to, _, _ in moves}
        if len(moves) == 1 or not any(rtype(a) == RTmp and rval(a) in dests for _, a, _ in moves):
            for to, a, k in moves:
                out.append('%s = %s;' % (self.tmp(to), self.val(a, k)))
            return
        tmps = []
        for n, (to, a, k) in enumerate(moves):  # a parallel copy
            t = self.scratch(k, n + 1)
            out.append('%s = %s;' % (t, self.val(a, k)))
            tmps.append(t)
        for (to, a, k), t in zip(moves, tmps):
            out.append('%s = %s;' % (self.tmp(to), t))

    def ret(self, j, out):
        if j is not None and j.type == D.Jretc:
            self.copy('bitcast<u32>(sret)', 'F', j.arg, D.typ[self.fn.retty].size, out)
            out.append('return;')
        elif self.retk is None:
            out.append('return;')
        elif j is None or j.type == D.Jret0:
            out.append('return %s;' % ('0.0f' if self.retk == Ks else '0'))
        else:
            out.append('return %s;' % self.val(j.arg, self.retk))

    def copy(self, da, darr, src, n, out):
        """n bytes from the address operand src to the byte address da of array darr, as whole words."""
        sarr, _ = self.mem(src)
        sa = self.addr(src)
        if n % 4:
            raise self.err('a copy of %d bytes: WGSL memory is 32-bit words, so a struct or array that is copied '
                           'must be a multiple of 4 bytes' % n)
        if n <= 64:
            for o in range(0, n, 4):
                out.append('%s = %s;' % (self.word(darr, da, o), self.word(sarr, sa, o)))
            return
        self.decl['xi0'] = 'i32'
        out.append('for (xi0 = 0; xi0 < %d; xi0 += 4) {' % n)
        out.append('%s = %s;' % (self.word(darr, self.plus(da, 'bitcast<u32>(xi0)')),
                                 self.word(sarr, self.plus(sa, 'bitcast<u32>(xi0)'))))
        out.append('}')

    @staticmethod
    def plus(a, x):
        return '(%s + %s)' % (ulit(a) if isinstance(a, int) else a, x)

    # ---- instructions

    def body(self, b, out):
        args = []
        for i in b.ins[:b.nins]:
            o = i.op
            if D.ispar(o) or o in (D.Onop, D.Odbgloc):
                continue
            if D.isarg(o):
                args.append(i)
            elif o == D.Ocall:
                self.call(i, args, out)
                args = []
            elif rtype(i.to) == RTmp and rval(i.to) in self.kaddr:
                continue  # an address that is a constant: written where it is used
            else:
                self.ins(i, out)

    def load(self, i, o, out):
        k = i.cls
        arr, _ = self.mem(i.arg[0])
        a = self.addr(i.arg[0])
        w = self.word(arr, a)
        if o == D.Oload:
            if k == Kd:
                raise self.err(_DOUBLE)
            if k == Kl:
                raise self.err('a pointer or a 64-bit integer read from memory; ' + _WIDE)
            e = 'bitcast<%s>(%s)' % ('f32' if k == Ks else 'i32', w)
        elif o in (D.Oloadsw, D.Oloaduw):
            e = 'bitcast<i32>(%s)' % w
        else:
            bits, sh = (8, self.bitpos(a, 3)) if o in (D.Oloadsb, D.Oloadub) else (16, self.bitpos(a, 2))
            if o in (D.Oloadub, D.Oloaduh):
                e = 'bitcast<i32>((%s >> %s) & %du)' % (w, sh, (1 << bits) - 1)
            else:
                e = '(bitcast<i32>((%s >> %s) << %du) >> %du)' % (w, sh, 32 - bits, 32 - bits)
        out.append('%s = %s;' % (self.tmp(i.to), e))

    def store(self, i, o, out):
        arr, b = self.mem(i.arg[1])
        if b == 'D':
            raise self.err('a store to a global: globals are constants in WGSL (each thread would get its own copy); '
                           'pass a buffer, or use __gpu_shared')
        a = self.addr(i.arg[1])
        w = self.word(arr, a)
        if isinstance(b, tuple):
            self.written.add(b[1])
        if o == D.Ostorew:
            out.append('%s = %s;' % (w, self.uval(i.arg[0])))
        elif o == D.Ostores:
            out.append('%s = bitcast<u32>(%s);' % (w, self.val(i.arg[0], Ks)))
        elif o in (D.Ostoreb, D.Ostoreh):
            if b != 'F':
                raise self.err('a store of 8 or 16 bits to a buffer: WGSL buffers are 32-bit words, and two threads '
                               'storing into one word would lose one of the stores; store a whole int or unsigned')
            m, sh = (255, self.bitpos(a, 3)) if o == D.Ostoreb else (65535, self.bitpos(a, 2))
            out.append('%s = (%s & ~(%du << %s)) | ((%s & %du) << %s);' % (w, w, m, sh, self.uval(i.arg[0]), m, sh))
        elif o == D.Ostored:
            raise self.err(_DOUBLE)
        else:
            raise self.err('a pointer or a 64-bit integer stored to memory; ' + _WIDE)

    def ins(self, i, out):
        o, k = i.op, i.cls
        a0, a1 = i.arg
        if k == Kd and rtype(i.to) == RTmp:
            raise self.err(_DOUBLE)
        if o in _VLOAD:
            o = _VLOAD[o]
        elif o in _VSTORE:
            o = _VSTORE[o]

        def put(e):
            out.append('%s = %s;' % (self.tmp(i.to), e))

        if o in (D.Oadd, D.Osub, D.Omul, D.Oand, D.Oor, D.Oxor) or (o in (D.Odiv, D.Orem) and k != Kl):
            a, b = self.operands(i, k, out)
            if o == D.Oadd and k != Ks and '0' in (a, b):  # a pointer parameter's own offset
                put(b if a == '0' else a)
            else:
                put('%s %s %s' % (a, _BIN[o], b))
        elif o in (D.Oudiv, D.Ourem) and k == Kw:
            x = self.scratch(Kw)
            out.append('%s = %s;' % (x, self.val(a0, Kw)))
            put('bitcast<i32>(bitcast<u32>(%s) %s %s)' % (x, '/' if o == D.Oudiv else '%', self.uval(a1)))
        elif o in (D.Odiv, D.Orem, D.Oudiv, D.Ourem):
            raise self.err('a 64-bit division; ' + _WIDE)
        elif o in (D.Oshl, D.Osar, D.Oshr):
            if k == Kl and o != D.Oshl:
                raise self.err('a 64-bit shift; ' + _WIDE)
            if self.isconst(a1):
                n = self.kof(a1)[2] & (31 if k == Kw else 63)
                if n >= 32:
                    put('0')
                    return
                sh = '%du' % n
            elif k == Kl:
                raise self.err('a 64-bit shift; ' + _WIDE)
            else:
                sh = '(%s & 31u)' % self.uval(a1)
            x = self.val(a0, k)
            if self.isconst(a0):
                x = self.scratch(Kw)
                out.append('%s = %s;' % (x, self.val(a0, k)))
            if o == D.Oshr:
                put('bitcast<i32>(bitcast<u32>(%s) >> %s)' % (x, sh))
            else:
                put('%s %s %s' % (x, '<<' if o == D.Oshl else '>>', sh))
        elif o == D.Oneg:
            put('-%s' % self.val(a0, k))
        elif o == D.Ocopy:
            put(self.val(a0, k))
        elif D.Ocmpw <= o <= D.Ocmpw1:
            n = o - D.Ocmpw
            if n < 6:
                a, b = self.operands(i, Kw, out)
                put('i32(%s %s %s)' % (a, _ICMP[n], b))
            else:
                put('i32(%s %s %s)' % (self.uval(a0), _ICMP[n], self.uval(a1)))
        elif D.Ocmpl <= o <= D.Ocmpl1:
            self.cmpl(i, o - D.Ocmpl, put)
        elif D.Ocmps <= o <= D.Ocmps1:
            n = o - D.Ocmps
            a, b = self.operands(i, Ks, out)
            if n < 6:
                put('i32(%s %s %s)' % (a, _FCMP[n], b))
            elif n == 6:  # ordered
                put('i32((%s == %s) & (%s == %s))' % (a, a, b, b))
            else:
                put('i32((%s != %s) | (%s != %s))' % (a, a, b, b))
        elif D.Ocmpd <= o <= D.Ocmpd1 or o in (D.Oexts, D.Otruncd, D.Odtosi, D.Odtoui):
            raise self.err(_DOUBLE)
        elif D.isload(o):
            self.load(i, o, out)
        elif D.isstore(o):
            self.store(i, o, out)
        elif o == D.Oextsb:
            put('((%s << 24u) >> 24u)' % self.val(a0, Kw))
        elif o == D.Oextsh:
            put('((%s << 16u) >> 16u)' % self.val(a0, Kw))
        elif o in (D.Oextub, D.Oextuh):
            put('(%s & %d)' % (self.val(a0, Kw), 255 if o == D.Oextub else 65535))
        elif o in (D.Oextsw, D.Oextuw):
            put(self.val(a0, Kw))
        elif o in (D.Ostosi, D.Ostoui):
            if k == Kl:
                raise self.err('a float converted to a 64-bit integer; ' + _WIDE)
            put('i32(%s)' % self.val(a0, Ks) if o == D.Ostosi else 'bitcast<i32>(u32(%s))' % self.val(a0, Ks))
        elif o == D.Oswtof:
            put('f32(%s)' % self.val(a0, Kw))
        elif o == D.Ouwtof:
            put('f32(%s)' % self.uval(a0))
        elif o in (D.Osltof, D.Oultof):
            f = self.flavor(a0)
            if 'S' in f:
                put('f32(%s)' % self.val(a0, Kl))
            elif 'Z' in f:
                put('f32(%s)' % self.uval(a0))
            else:
                raise self.err('a 64-bit integer converted to float; ' + _WIDE)
        elif o == D.Ocast:
            if k == Ks:
                put('bitcast<f32>(%s)' % self.val(a0, Kw))
            elif k == Kw:
                put('bitcast<i32>(%s)' % self.val(a0, Ks))
            else:
                raise self.err(_DOUBLE)
        elif o in (D.Ordfpcr, D.Ordfpsr):  # one rounding mode, no exception flags
            put('0')
        elif o in (D.Owrfpcr, D.Owrfpsr):
            return
        elif o == D.Ofma0:
            self.fmaadd = a0
        elif o == D.Ofma1:
            put('fma(%s, %s, %s)' % (self.val(a0, Ks), self.val(a1, Ks), self.val(self.fmaadd, Ks)))
        elif o == D.Osel0:
            self.selc = a0
        elif o == D.Osel1:
            if rtype(self.selc) == RTmp and self.fn.tmp[rval(self.selc)].cls == Kl and not self.flavor(self.selc):
                raise self.err('a test of a pointer or a 64-bit integer; ' + _WIDE)
            a, b = self.val(a0, k), self.val(a1, k)
            if self.isconst(a0) and self.isconst(a1):  # two literals have no type of their own
                a = ('f32(%s)' if k == Ks else 'i32(%s)') % a
            put('select(%s, %s, %s != 0)' % (b, a, self.val(self.selc, Kw)))
        elif o == D.Oblit0:
            self.blit = (a0, a1)
        elif o == D.Oblit1:
            src, dst = self.blit
            arr, b = self.mem(dst)
            if b == 'D':
                raise self.err('a copy into a global: globals are constants in WGSL')
            if isinstance(b, tuple):
                self.written.add(b[1])
            self.copy(self.addr(dst), arr, src, abs(rsval(a0)), out)
        elif o in _UNF:
            put('%s(%s)' % (_UNF[o], self.val(a0, Ks)))
        elif o in (D.Ofmin, D.Ofmax):
            a, b = self.operands(i, Ks, out)
            put('%s(%s, %s)' % ('min' if o == D.Ofmin else 'max', a, b))
        elif o == D.Ofround:  # half away from zero (WGSL's round is ties to even)
            x, t = self.val(a0, Ks), self.scratch(Ks)
            out.append('%s = trunc(%s);' % (t, x))
            put('select(%s, %s + sign(%s), abs(%s - %s) >= 0.5f)' % (t, t, x, x, t))
        elif o in (D.Obclz, D.Obctz, D.Obpopcnt) and k == Kw:
            name = {D.Obclz: 'countLeadingZeros', D.Obctz: 'countTrailingZeros', D.Obpopcnt: 'countOneBits'}[o]
            put('%s(%s)' % (name, self.val(a0, Kw)))
        elif o == D.Obswap and k == Kw:
            x = self.scratch(Kw)
            out.append('%s = %s;' % (x, self.val(a0, Kw)))
            u = 'bitcast<u32>(%s)' % x
            put('bitcast<i32>((%s >> 24u) | ((%s >> 8u) & 65280u) | ((%s << 8u) & 16711680u) | (%s << 24u))'
                % (u, u, u, u))
        elif o == D.Obswap16:
            x = self.scratch(Kw)
            out.append('%s = %s;' % (x, self.val(a0, Kw)))
            put('(((%s >> 8u) & 255) | ((%s & 255) << 8u))' % (x, x))
        elif o in (D.Obclz, D.Obctz, D.Obpopcnt, D.Obswap, D.Osmulh, D.Oumulh):
            raise self.err('a 64-bit bit operation; ' + _WIDE)
        elif o == D.Ogpuid:
            n = rsval(a0) if rtype(a0) == RInt else self.fn.con[rval(a0)].i
            if n not in _GPUID:
                raise self.err('gpu_lane_id() and the like are NVIDIA\'s: WGSL has thread, block and grid ids only'
                               if n in (16, 17, 18) else 'no GPU query %d' % n)
            g = _GPUID[n]
            if not self.entry and g[0] != 'B':
                self.usegid = True
                g = 'G_' + g
            put('bitcast<i32>(%s)' % g)
        elif o in (D.Oh2f, D.Of2h):
            raise self.err('half floats are not available in WGSL kernels yet')
        elif o in (D.Ovastart, D.Ovaarg):
            raise self.err('variadic functions are not supported in GPU code')
        else:
            raise self.err('wgsl: unsupported instruction %s' % D.optab[o].name)

    def cmpl(self, i, n, put):
        """A comparison of class l operands: two addresses into one buffer, or two numbers known from their low 32
        bits."""
        a0, a1 = i.arg
        b0, b1 = self.baseof(a0), self.baseof(a1)
        if b0 not in (N, X, None) or b1 not in (N, X, None):
            if b0 != b1:
                raise self.err('a comparison of addresses of two different buffers, or of an address with a number '
                               '(a null test): an address in WGSL is an offset into one buffer')
            signed = n < 6
        else:
            f = set(self.flavor(a0)) & set(self.flavor(a1))
            if 'S' in f:
                signed = n < 6
            elif 'Z' in f:
                signed = False
            else:
                raise self.err('a 64-bit comparison; ' + _WIDE)
        if signed:
            put('i32(%s %s %s)' % (self.val(a0, Kl), _ICMP[n], self.val(a1, Kl)))
        else:
            put('i32(%s %s %s)' % (self.uval(a0), _ICMP[n], self.uval(a1)))

    # ---- calls

    def callee(self, i):
        c = i.arg[0]
        if rtype(c) == RCon and self.fn.con[rval(c)].type == CAddr and self.fn.con[rval(c)].i == 0:
            return symname(self.fn.con[rval(c)].sym)
        raise self.err('calls through function pointers are not supported in GPU code')

    def call(self, i, args, out):
        name = self.callee(i)
        if name == '__cimo_gpu_barrier':
            out.append('workgroupBarrier();')
            return
        if name in ('__cimo_gpu_asm', '__cimo_gpu_asmout'):
            raise self.err('__gpu_asm is target instructions (PTX): WGSL has none')
        if name.startswith('__cimo_gpu_tex_') and name[15:] in _TEXOPS:
            self.texcall(name[15:], i, args, out)
            return
        fmt = _MATH.get(name)
        if fmt is not None and not self.mod.defines(name):
            vals = []
            for n, a in enumerate(args):
                if a.op != D.Oarg or a.cls != Ks:
                    raise self.err('%s() takes float arguments' % name)
                v = self.val(a.arg[0], Ks)
                if self.isconst(a.arg[0]):  # a call on constants alone is evaluated by the WGSL compiler: keep it ours
                    x = self.scratch(Ks, 8 + n)
                    out.append('%s = %s;' % (x, v))
                    v = x
                vals.append(v)
            e = fmt.format(*vals)
            if rtype(i.to) == RTmp:
                out.append('%s = %s;' % (self.tmp(i.to), e))
            return
        self.calls.add(name)
        area = self.areas[id(i)]
        copies = iter(area['copies'])
        vals = []
        if 'sret' in area:
            vals.append(self.kexpr(('F', None, area['sret'])))
        for a in args:
            if a.op == D.Oargv:
                raise self.err('variadic calls are not supported in GPU code (%s)' % name)
            if a.op == D.Oarge:
                raise self.err('env arguments are not supported in GPU code')
            if a.op == D.Oargc:
                c = ('F', None, next(copies))
                v = self.kint(c)
                self.copy(v if v is not None else 'bitcast<u32>(%s)' % self.kexpr(c), 'F', a.arg[1],
                          D.typ[rval(a.arg[0])].size, out)
                vals.append(self.kexpr(c))
            elif a.cls == Kd:
                raise self.err(_DOUBLE)
            elif a.cls == Kl:
                if self.baseof(a.arg[0]) != 'F':
                    raise self.err('%s() was not inlined and is passed a pointer to a buffer, a texture or a 64-bit '
                                   'integer: in WGSL a function that is called can take numbers and local arrays only'
                                   % name)
                vals.append(self.val(a.arg[0], Kl))
            else:
                vals.append(self.val(a.arg[0], a.cls))
        e = 'f_%s(%s)' % (mangle(name), ', '.join(vals))
        if rtype(i.to) == RTmp and 'sret' not in area:
            if i.cls in (Kl, Kd):
                raise self.err(_DOUBLE if i.cls == Kd else '%s() returns a pointer or a 64-bit integer; %s'
                               % (name, _WIDE))
            out.append('%s = %s;' % (self.tmp(i.to), e))
        else:
            out.append('%s;' % e)

    # ---- textures (<cimo/gpu.h>): the kernel's texture parameters are T<n>, a sampled one's sampler S<n>

    def texcall(self, op, i, args, out):
        what, ct = _TEXOPS[op]
        if not args or args[0].cls != Kl:
            raise self.err('%s: no texture' % what)
        ka = self.kof(args[0].arg[0])
        if ka is None or not isinstance(ka[0], tuple) or ka[0][0] != 'T':
            raise self.err('%s() is given a texture that is not one of the kernel\'s texture parameters: a texture is '
                           'passed as itself (not through memory, a choice between two textures, or a function that '
                           'was not inlined)' % what)
        if ka[2]:
            raise self.err('%s() is given a texture plus an offset' % what)
        n = ka[0][1]
        kind = self.texpar[n]
        v = [a.arg[0] for a in args[1:]]
        if op == 'query':
            q = self.kof(v[0])
            if q is None or q[0] != N or not 0 <= q[2] <= 3:
                raise self.err('a texture query (gpu_texture_width() and the like) takes a constant 0 to 3')
            q = q[2]
            lev = self.kof(v[1])
            lev = '' if kind[0] == 'storage' or (lev is not None and lev[0] == N and lev[2] == 0) else \
                ', %s' % self.val(v[1], Kw)
            if q < 2:
                e = 'bitcast<i32>(textureDimensions(T%d%s).%s)' % (n, lev, 'xy'[q])
            elif q == 2:
                e = 'bitcast<i32>(textureNumLayers(T%d))' % n if kind[0] == 'texture' and kind[2] == '2d_array' else '1'
            else:
                e = 'bitcast<i32>(textureNumLevels(T%d))' % n if kind[0] == 'texture' else '1'
            if rtype(i.to) == RTmp:
                out.append('%s = %s;' % (self.tmp(i.to), e))
            return
        if op.startswith('store'):
            if kind[0] != 'storage':
                raise self.err('gpu_store() into a sampled texture: only a storage texture (gpu_storage2d_...) is '
                               'written')
            if STORAGE[kind[1]] != ct:
                raise self.err('gpu_store() into a %s storage texture takes %s channels'
                               % (kind[1], {'f': 'float', 'u': 'unsigned', 'i': 'int'}[STORAGE[kind[1]]]))
            if ct == 'f':
                ch = [self.val(r, Ks) for r in v[2:6]]
            elif ct == 'u':
                ch = [self.uval(r) for r in v[2:6]]
            else:
                ch = [self.val(r, Kw) for r in v[2:6]]
            out.append('textureStore(T%d, vec2<i32>(%s, %s), vec4<%s>(%s));'
                       % (n, self.val(v[0], Kw), self.val(v[1], Kw), _WTYPE[ct], ', '.join(ch)))
            return
        if kind[0] != 'texture':
            raise self.err('%s() of a storage texture: a storage texture is written only (gpu_store())' % what)
        if kind[1] != ct:
            raise self.err('%s() of %s texture: %s' % (what, {'f': 'a float', 'u': 'an unsigned',
                                                             'i': 'an int'}[kind[1]],
                           'an integer texture is not filtered: read its texels with gpu_load()' if op == 'sample'
                           else 'its texels are read into %s' % {'f': 'float', 'u': 'unsigned', 'i': 'int'}[kind[1]]))
        arr = kind[2] == '2d_array'
        if arr != op.endswith('_layer'):
            raise self.err('%s() of %s: %s' % (what, 'an array texture' if arr else 'a texture that is not an array',
                                               'use %s_layer(), which takes the layer' % what if arr else
                                               'use %s()' % what[:-6]))
        op = op.replace('_layer', '')
        layer = ', %s' % self.val(v[0], Kw) if arr else ''
        x = _VSCRATCH[ct]
        self.decl[x] = 'vec4<%s>' % _WTYPE[ct]
        if op == 'sample':
            self.sampled.add(n)
            out.append('%s = textureSampleLevel(T%d, S%d, vec2<f32>(%s, %s)%s, %s);'
                       % (x, n, n, self.val(v[1], Ks), self.val(v[2], Ks), layer, self.val(v[3], Ks)))
        else:
            out.append('%s = textureLoad(T%d, vec2<i32>(%s, %s)%s, %s);'
                       % (x, n, self.val(v[1], Kw), self.val(v[2], Kw), layer, self.val(v[3], Kw)))
        dst = v[4]
        darr, b = self.mem(dst)
        if b == 'D':
            raise self.err('%s() into a global: globals are constants in WGSL' % what)
        if isinstance(b, tuple):
            self.written.add(b[1])
        a = self.addr(dst)
        for j, c in enumerate('xyzw'):
            out.append('%s = %s;' % (self.word(darr, a, 4 * j),
                                     '%s.%s' % (x, c) if ct == 'u' else 'bitcast<u32>(%s.%s)' % (x, c)))


def emitfn(fn, mod):
    mod.funcs.append(_Gen(fn, mod).run())


class DataBuilder:
    """Collects QBE's data stream into the module's variables: (name, align, bytes, relocs)."""

    def __init__(self, mod):
        self.mod = mod
        self.cur = None

    def __call__(self, d):
        if d.type == D.DStart:
            name = d.name[1:-1] if d.name.startswith('"') else d.name
            self.cur = [name, max(d.lnk.align, 1), bytearray(), [], 0]
            return
        cur = self.cur
        if d.type == D.DEnd:
            if cur[4]:
                cur[2] += bytes(cur[4])
            self.mod.datas[cur[0]] = (cur[1], bytes(cur[2]), cur[3])
            self.cur = None
            return
        if d.type == D.DZ:
            cur[4] += s64(d.num)
            return
        if cur[4]:
            cur[2] += bytes(cur[4])
            cur[4] = 0
        size = {D.DB: 1, D.DH: 2, D.DW: 4, D.DL: 8}[d.type]
        if d.isstr:
            from ....assembler import _string
            cur[2] += _string(d.str, 0)[0]
        elif d.isref:
            cur[3].append(len(cur[2]))
            cur[2] += bytes(size)
        else:
            cur[2] += (d.num & ((1 << (8 * size)) - 1)).to_bytes(size, 'little')


def _indent(lines, depth=1):
    out = []
    for l in lines:
        if l.startswith('}'):
            depth -= 1
        out.append('    ' * depth + l)
        if l.endswith('{'):
            depth += 1
    return out


def _words(b):
    b = bytes(b) + bytes(-len(b) % 4)
    return [int.from_bytes(b[o:o + 4], 'little') for o in range(0, len(b), 4)]


class Module:
    """The backend's output object (the `outf` of cimo.backend.main): the functions' WGSL, and text(kernel), the
    module of one kernel."""

    def __init__(self, info):
        info = info or {}
        self.kernels = list(info.get('#gpukernels', ()))
        self.shared = set(info.get('#gpushared', ()))
        self.sigs = info.get('#signatures', {})
        self.textures = info.get('#gputextures', {})
        self.funcs = []
        self.datas = {}
        self.databuilder = DataBuilder(self)

    def iskernel(self, name):
        return name in self.kernels

    def isshared(self, name):
        return name in self.shared

    def pointer_params(self, name):
        s = self.sigs.get(name)
        tex = self.textures.get(name, ())
        return [t.endswith('*') and n not in tex for n, t in enumerate(s[1])] if s else None

    def texture_params(self, name):
        """{parameter index: ('texture', channel type, dimension) or ('storage', format), or None for a __cimo_gpu_
        struct that is not a texture type}"""
        return {n: TEXTURES.get(tag) for n, tag in self.textures.get(name, {}).items()}

    def defines(self, name):
        """Whether the source has its own function of this name (its sinf, say, which then is the one called)."""
        return name in self.sigs

    def signature(self, kernel):
        """[(C type, kind)] of the kernel's parameters: kind 'w' (a 32-bit integer), 's' (float), 'p' (a pointer the
        kernel only reads through), 'P' (one it stores through), ('struct', size), ('texture', channel type 'f' 'u'
        or 'i', '2d' or '2d_array', 1 when it is sampled (and so has a sampler) else 0) or ('storage', format).
        Bindings: 0 the uniform Params, then the pointers in order, then the textures in order, each sampled one
        followed by its sampler."""
        f = self._kernel(kernel)
        ctypes_ = self.sigs.get(kernel, ('', ()))[1]
        if len(ctypes_) != len(f.params):
            ctypes_ = ('',) * len(f.params)
        return [(c, 'P' if p == 'p' and n in f.written else p + (int(n in f.sampled),) if p[0] == 'texture' else p)
                for n, (c, p) in enumerate(zip(ctypes_, f.params))]

    def _kernel(self, kernel):
        for f in self.funcs:
            if f.entry and f.fname == kernel:
                return f
        raise WgslError('no __gpu_kernel %s in the source' % kernel)

    def text(self, kernel):
        """The WGSL module of one kernel: the functions it reaches and the data they use."""
        byname = {f.fname: f for f in self.funcs}
        k = self._kernel(kernel)
        order, state = [], {}

        def visit(f, path):
            st = state.get(f.fname)
            if st == 1:
                raise WgslError('recursion is not supported in GPU code (%s)' % ' -> '.join(path + [f.fname]))
            if st == 2:
                return
            state[f.fname] = 1
            for c in sorted(f.calls):
                g = byname.get(c)
                if g is None:
                    raise WgslError('%s is not available in WGSL (called from %s)%s'
                                    % (c, f.fname, ': ' + _DOUBLE if c + 'f' in _MATH else ''))
                if g.entry:
                    raise WgslError('a GPU kernel cannot be called from GPU code (%s calls %s)' % (f.fname, c))
                visit(g, path + [f.fname])
            state[f.fname] = 2
            order.append(f)

        visit(k, [])
        out = ['// Generated by cimo: kernel %s' % kernel, '',
               'override BX: u32 = 1u;', 'override BY: u32 = 1u;', 'override BZ: u32 = 1u;', '']
        # parameters: scalars in a uniform struct, pointers as buffers
        members, bufs = [], []
        for n, p in enumerate(k.params):
            if p == 'p':
                bufs.append('@group(0) @binding(%d) var<storage, %s> m%d: array<u32>;'
                            % (len(bufs) + 1, 'read_write' if n in k.written else 'read', n))
            elif p in ('w', 's'):
                members.append('p%d: %s,' % (n, 'f32' if p == 's' else 'i32'))
            elif p[0] in ('texture', 'storage'):
                continue
            else:
                members += ['p%d_%d: u32,' % (n, j) for j in range((p[1] + 3) // 4)]
        if members:
            out += ['struct Params {'] + ['    ' + m for m in members] + ['}',
                                                                         '@group(0) @binding(0) var<uniform> U: Params;']
        out += bufs
        nb = len(bufs) + 1
        for n, p in enumerate(k.params):  # textures after the buffers, a sampled one's sampler after it
            if p[0] == 'storage':
                out.append('@group(0) @binding(%d) var T%d: texture_storage_2d<%s, write>;' % (nb, n, p[1]))
            elif p[0] == 'texture':
                out.append('@group(0) @binding(%d) var T%d: texture_%s<%s>;' % (nb, n, p[2], _WTYPE[p[1]]))
            else:
                continue
            nb += 1
            if n in k.sampled:
                out.append('@group(0) @binding(%d) var S%d: sampler;' % (nb, n))
                nb += 1
        # frames: one array for all the functions, each one's part after those of its callers
        fbase = {k.fname: 0}
        for f in reversed(order):
            for c in f.calls:
                fbase[c] = max(fbase.get(c, 0), fbase[f.fname] + f.frame)
        total = max(fbase[f.fname] + f.frame for f in order)
        for f in order:
            if not f.entry:
                out.append('const FB_%s: i32 = %d;' % (f.name, fbase[f.fname]))
        local = total and len(order) == 1
        if total and not local:
            out.append('var<private> F: array<u32, %d>;' % (total // 4))
        # constant data and shared memory
        for kind, refs in (('D', set().union(*(f.datarefs for f in order))),
                           ('S', set().union(*(f.sharedrefs for f in order)))):
            off, words = 0, []
            for name in sorted(refs):
                d = self.datas.get(name)
                if d is None:
                    raise WgslError('%s: %s' % (name, 'dynamic shared memory (extern __gpu_shared) is not available '
                                                'in WGSL yet: give the array a size' if kind == 'S' else
                                                'not a global of this source (the address of a function is not '
                                                'supported in GPU code)'))
                align, init, relocs = d
                if relocs:
                    raise WgslError('%s: addresses in data are not supported in WGSL' % name)
                if kind == 'S' and any(init):
                    raise WgslError('__gpu_shared object %s cannot have an initializer' % name)
                off = (off + max(align, 4) - 1) & -max(align, 4)
                words += [0] * (off // 4 - len(words)) + _words(init)
                out.append('const %sO_%s: i32 = %d;' % (kind, mangle(name), off))
                off = len(words) * 4
            if words and kind == 'D':
                out.append('var<private> DATA: array<u32, %d> = array<u32, %d>(%s);'
                           % (len(words), len(words), ', '.join('%du' % w for w in words)))
            elif words:
                out.append('var<workgroup> SH: array<u32, %d>;' % len(words))
        gid = any(f.usegid for f in order)
        if gid:
            out += ['var<private> G_lid: vec3<u32>;', 'var<private> G_wid: vec3<u32>;',
                    'var<private> G_nwg: vec3<u32>;']
        for f in order:
            out.append('')
            if f.entry:
                out += ['@compute @workgroup_size(BX, BY, BZ)',
                        'fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, '
                        '@builtin(num_workgroups) nwg: vec3<u32>) {']
                head = ['var F: array<u32, %d>;' % (total // 4)] if local else []
                if gid:
                    head += ['G_lid = lid;', 'G_wid = wid;', 'G_nwg = nwg;']
                out += _indent(head + f.lines)
            else:
                out.append('fn f_%s(%s)%s {' % (f.name, ', '.join('%s: %s' % s for s in f.sig),
                                               ' -> %s' % f.rettype if f.rettype else ''))
                out += _indent(f.lines)
            out.append('}')
        return '\n'.join(out) + '\n'
