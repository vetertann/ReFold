"""Default-off sufficient child demands; no placements or map certificates.

The backwards branch uses REAL closed singleton bands followed by a REAL
final row. It is deliberately smaller than the full Step197 row relation.
Known-rectangle side/header rows use exact REAL/paired/clipped span domains;
their actual chart, B identity and seed are still made by leaf_charts.
"""
from itertools import permutations


def span_domains(k, fixed, fixed_real, variable_real, fixed_b,
                 variable_b, n, paired, clipped):
    """Exact integer variable-span union for existing rectangle charts.

Each B pair is (low,high), referring to the actual square. Zero real
counts require the corresponding span to be N, never a local free edge.
"""
    if fixed_real == 0 and fixed != n:return ()
    domains=[]
    def add(lo,hi):
        lo=max(1,lo);hi=min(n,hi)
        if variable_real==0:lo=max(lo,n);hi=min(hi,n)
        if lo<=hi:domains.append((lo,hi))
    tangent_ok=not fixed_real or fixed>=fixed_real*k
    if tangent_ok:
        if fixed_real and fixed==fixed_real*k:
            add(variable_real*k,n)
        elif variable_real:
            add(variable_real*k,variable_real*k)
    # A selected B needs its opposite real side. Exactly one B on its axis.
    fixed_return=sum(fixed_b)==1
    variable_return=sum(variable_b)==1
    if paired:
        if fixed_return and fixed==2*k:add(variable_real*k,n)
        if variable_return and tangent_ok:add(2*k,2*k)
    if clipped:
        if fixed_return and k<fixed<2*k:
            add(max(variable_real*k,variable_real*(2*k-fixed)+1),n)
        if variable_return and tangent_ok:
            # fixed > fixed_real*(2k-variable), strict positive seed.
            lo=k+1
            if fixed_real:lo=max(lo,2*k-(fixed+fixed_real-1)//fixed_real+1)
            add(lo,2*k-1)
    merged=[]
    for lo,hi in sorted(domains):
        if merged and lo<=merged[-1][1]+1:
            merged[-1]=(merged[-1][0],max(hi,merged[-1][1]))
        else:merged.append((lo,hi))
    return tuple(merged)


def sum_witnesses(domains,total,spend=lambda count=1:None):
    """Solve row sums from span intervals; the last span is a complement."""
    if not domains:
        if total==0:yield ()
        return
    if any(not row for row in domains):return
    lower=[min(a for a,b in row) for row in domains]
    upper=[max(b for a,b in row) for row in domains]
    def visit(i,remaining,prefix):
        spend()
        if i==len(domains):
            if remaining==0:yield prefix
            return
        floor=sum(lower[i+1:]);ceiling=sum(upper[i+1:])
        for lo,hi in domains[i]:
            for value in range(max(lo,remaining-ceiling),min(hi,remaining-floor)+1):
                spend();yield from visit(i+1,remaining-value,prefix+(value,))
    yield from visit(0,total,())


def band_requirements(lengths,n,spend=lambda count=1:None):
    """Actual child indices once: closed singleton bands then nonempty row.

    W=2*sum(final), H>=2*sum(closed)+max(final). This selects the
    fixed-width sufficient REAL branch, not the wider final-row slack law.
    The latter and all other layouts remain in the unchanged fallback.
    """
    for order in permutations(range(len(lengths))):
        for cut in range(len(order)):
            spend();closed,final=order[:cut],order[cut:]
            width=2*sum(lengths[i] for i in final)
            height=2*sum(lengths[i] for i in closed)+max(lengths[i] for i in final)
            if width<=n and height<=n and all(width>=2*lengths[i] for i in closed):
                yield dict(kind='REAL_BANDS_FINAL_ROW',closed=closed,final=final,
                           width=width,min_height=height)


def invert_collar(demand,k):
    """Restricted real-left/right/start, actual-B-final collar inverse."""
    return dict(width=demand['width']+2*k,min_height=demand['min_height']+k)
