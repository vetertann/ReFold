"""Original P57 regional variable/whole-hinge decision order."""
from . import regional_assignment as ra
from ..regional_pleats import _on
import time
class RegionalDecisionPolicy:
    def _simple_border_hinges(self):
        """Identify a border hinge with no transverse pleat at its midpoint.

        Deferral changes ordering only. Source geometry must establish the
        simple case; reconstructed mixed-source variables keep normal order.
        """
        sources = {source.id: source.segment for source in getattr(self.model, 'sources', ())}
        if not sources:
            return set()
        pleats = tuple(segment for segment in sources.values() if segment.role == 'pleat')
        result = set()
        for i, variable in enumerate(self.model.variables):
            if variable.kind != 'hinge' or not variable.atoms:
                continue
            self.budget.work()
            if time.monotonic() >= self.deadline:
                raise TimeoutError('native hinge classification deadline')
            identifiers = {self.model.atoms[e].source_id for e in variable.atoms}
            if len(identifiers) != 1:
                continue
            segment = sources.get(next(iter(identifiers)))
            if segment is None or not any(ra._boundary(point, self.model.grid_size)
                                          for point in (segment.p1, segment.p2)):
                continue
            midpoint = tuple((a+b)/2 for a, b in zip(segment.p1, segment.p2))
            direction = tuple(b-a for a, b in zip(segment.p1, segment.p2))
            for pleat in pleats:
                self.budget.work()
                if time.monotonic() >= self.deadline:
                    raise TimeoutError('native hinge classification deadline')
                if _on(midpoint, pleat) and sum(
                        d*(b-a) for d, a, b in zip(direction, pleat.p1, pleat.p2)) == 0:
                    break
            else:
                result.add(i)
        return result

    def restrictions(self,domains):
        # One child fixes the entire hinge mode. Its ordinary propagation
        # therefore updates activity and every dependent pleat phase together.
        decision = self.choose(domains)
        if decision is None:
            return None
        i,choices = decision
        kind = 'whole_hinge_mode' if self.model.variables[i].kind == 'hinge' else 'source_mode'
        return i,[1 << k for k in choices],kind

    def choose(self, domains):
        i = None
        for region in self.regions.groups:
            ready = [j for j in region.variables if domains[j].bit_count()>1
                     and self.model.variables[j].kind != 'hinge' and self.guards[j]
                     and all(domains[h].bit_count()==1 for h in self.guards[j])]
            if ready:
                i = min(ready,key=lambda j:(self.model.variables[j].kind!='pleat',
                    domains[j].bit_count(),-len(self.model.variable_relations[j]),j))
                break
            hinges = [j for j in region.hinges if domains[j].bit_count() > 1]
            if hinges:
                i = min(hinges,key=lambda j:(j in getattr(self,'simple_hinges',()), domains[j].bit_count(),
                    -sum(any(domains[v].bit_count()>1 for v in self.model.relations[r].variables)
                         for r in self.model.variable_relations[j] if r in region.relations),j))
                break
            # Complete the current region when its dependent choices can be
            # evaluated now. A cross-region hinge guard explicitly defers it.
            ready = [j for j in region.variables if domains[j].bit_count()>1
                     and all(domains[h].bit_count()==1 for h in self.guards[j])]
            if ready:
                i = min(ready,key=lambda j:(self.model.variables[j].kind!='pleat',
                    domains[j].bit_count(),-len(self.model.variable_relations[j]),j))
                break
        if i is None:
            # Current region's shared pleats are deferred until their hinge
            # guards resolve. They retain one identity across every region.
            unresolved = [i for i, mask in enumerate(domains) if mask.bit_count() > 1]
            if not unresolved:
                return None
            i = min(unresolved, key=lambda j: (self.model.variables[j].kind != 'pleat',
                domains[j].bit_count(), -len(self.model.variable_relations[j]), j))
        variable = self.model.variables[i]
        choices = list(ra._indices(domains[i]))
        preferred_activity = self.preferences.get(str(i))
        choices.sort(key=lambda k: (preferred_activity is not None and
            (variable.values[k] != 'inactive') != preferred_activity,
            k != variable.preferred, k))
        return i, choices
