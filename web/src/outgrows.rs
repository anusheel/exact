use super::{depends, Active};
use crate::lowering::Expr;
use crate::plan::Plan;
use crate::regions::{emitted_handlers, emitted_node};
use exact_plan::{BindingKind, NodesRow, TypeKind};

/// Whether a page that nothing else makes live has a site beyond the small script: an action that
/// takes several values or those of an event, writes in a branch or changes a list, a changing
/// name or state of a control, or a repeated row that changes or answers an event. The page then
/// runs each action as a turn, like the pages with regions.
pub(crate) fn outgrows(plan: &Plan) -> bool {
    use TypeKind::{Bool, Number, String};
    *plan.facts.outgrows.get_or_init(|| {
        if plan.router.is_some()
            || crate::resource::independent_live(plan)
            || crate::height_drag::selected(plan).is_some()
        {
            return false;
        }
        let mut probe = Active::default();
        // A scalar that does not start from a constant is refused for itself, not for its actions.
        for (id, slot) in plan.slots.iter().enumerate() {
            if matches!(plan.type_(slot.ty).kind, Number | String | Bool) {
                probe.slots.insert(id as u32, Expr::Unit);
            }
        }
        if emitted_handlers(plan).any(|id| probe.handler(plan, id).is_err()) {
            return true;
        }
        let nodes = || {
            let all = plan.view_nodes().map(|(_, node)| node);
            all.filter(move |node| emitted_node(plan, node))
        };
        let restyles = |node: NodesRow| {
            crate::plan::bindings(plan, &node)
                .any(|b| b.kind == BindingKind::Style && depends(plan, b.expr))
        };
        let mut beyond = |node: NodesRow| {
            crate::admission::repeats_active(plan, &node)
                || crate::plan::bindings(plan, &node).any(|b| {
                    !crate::projection::props::fixed_markup(plan, &node, &b)
                        && probe.binding(plan, &node, &b).is_err()
                })
        };
        // Nothing changes without an action. A changing style chooses its script itself.
        (!plan.handlers.is_empty() || !plan.timers.is_empty())
            && !nodes().any(restyles)
            && nodes().any(&mut beyond)
    })
}
