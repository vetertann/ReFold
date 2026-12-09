"""Default-off PROXY local completion preference, never a physical gate.

The compact phase is an ordering subdomain. A completed local negative alone
permits unrestricted fallback; any resource/geometry exception propagates.
"""
POLICY = 'compact_closed_leaf_pocket_first_v1'
PHASES = ('COMPACT_CLOSED', 'UNRESTRICTED')
COUNT_POLICY = 'fewer_closed_leaf_pocket_per_compact_phase_v1'


def closed_minimum_reason(rect,n,k,phase):
    if phase!='COMPACT_CLOSED':return None
    x0,y0,x1,y1=rect
    closed=x0>0 and y0>0 and x1<n and y1<n
    if closed and (x1-x0!=2*k or y1-y0!=2*k):return 'closed_not_minimum'
    return None


def choose_leaf_completion(solve_phase, *, spend, context, counters):
    """Use the same finite leaf-pocket enumerator under two explicit phases.

    Caller eligibility is original non-root leaf-only pocket. A callback returns
    None only after its finite local search completes. Do not catch exceptions:
    UNKNOWN, resource limits and genuine admission failures cannot mean empty.
    """
    for phase in PHASES:
        context(phase);spend()
        if counters is not None:
            entries=counters['phase_entries'];entries[phase]=entries.get(phase,0)+1
        result=solve_phase(phase)
        if result is None:
            if counters is not None:
                misses=counters['phase_exhausted'];misses[phase]=misses.get(phase,0)+1
            continue
        if counters is not None:
            completed=counters['phase_completed'];completed[phase]=completed.get(phase,0)+1
        stamp={'policy':POLICY,'phase':phase,
               'compact_phase_result':'COMPLETE' if phase=='COMPACT_CLOSED' else 'EXHAUSTED_LOCAL_DOMAIN'}
        # Every selected record belongs to this original leaf-only pocket.
        # Charge the actual metadata-copy work as well as phase enumeration.
        context(phase+':selected_records');spend(len(result))
        return tuple(dict(row,closed_terminal_preference=dict(stamp)) for row in result)
    return None


def _count_inc(counters,key,count=1):
    counters[key]=counters.get(key,0)+count


def count_preference_eligible(joint,root,branches,*,spend,context,counters):
    """Only original non-root leaf pockets have a complete local count domain."""
    context(None,'closed_count_eligibility')
    _count_inc(counters,'eligibility_queries');spend()
    if joint==root:return False
    for edge,child in branches:
        context(edge['name'],'closed_count_eligibility_branch')
        _count_inc(counters,'eligibility_branch_work');spend()
        if child is not None:return False
    return True


def count_closed_leaf_records(records,n,*,spend,context,counters):
    """Count original owners against actual global B, including both mates."""
    count=0
    for record in records:
        context(record['branch'],'closed_count_record')
        _count_inc(counters,'count_record_work');spend()
        if record['kind']!='flap':raise ValueError('closed-count pocket contains an original river')
        x0,y0,x1,y1=record['outer_rect']
        count+=int(x0>0 and y0>0 and x1<n and y1<n)
    return count


def choose_fewer_closed_completion(solve_cap,*,leaf_count,want_mixed,phase,n,
                                   spend,context,counters):
    """Ascending nested caps inside one geometric phase; no exception fallback.

    A callback returns None only after its complete capped local search. The
    last cap is the original leaf count and therefore retains the entire phase.
    context receives (original_branch_or_None, phase_description).
    """
    empty=[]
    for cap in range(1 if want_mixed else 0,leaf_count+1):
        description=phase+':cap:'+str(cap)
        counters['last_cap']={'phase':phase,'closed_cap':cap}
        context(None,'closed_cap_entry:'+description)
        _count_inc(counters,'cap_entry_work');spend()
        key=phase+':'+str(cap)
        entries=counters.setdefault('cap_entries',{});entries[key]=entries.get(key,0)+1
        result=solve_cap(cap)
        if result is None:
            context(None,'closed_cap_completed_none:'+description)
            _count_inc(counters,'cap_none_work');spend()
            misses=counters.setdefault('cap_completed_none',{});misses[key]=misses.get(key,0)+1
            empty.append(cap)
            continue
        actual=count_closed_leaf_records(result,n,spend=spend,
            context=lambda branch,event:context(branch,event+':'+description),counters=counters)
        if len(result)!=leaf_count:raise ValueError('closed-count completion omits original leaf records')
        if actual>cap or (want_mixed and actual<1):raise ValueError('selected closed count violates its completed cap or mixed request')
        successes=counters.setdefault('cap_selected',{});successes[key]=successes.get(key,0)+1
        stamp={'policy':COUNT_POLICY,'phase':phase,'selected_cap':cap,
               'actual_closed_count':actual,'completed_empty_caps':list(empty),
               'want_mixed':want_mixed,'original_leaf_count':leaf_count}
        context(None,'closed_cap_selected_records:'+description)
        _count_inc(counters,'selected_record_copy_work',len(result));spend(len(result))
        return tuple(dict(record,closed_terminal_count_preference=dict(stamp)) for record in result)
    return None
