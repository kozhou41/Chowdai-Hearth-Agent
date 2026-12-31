"""Experiment A: train independent EOT value from R1 on B's aligned pairs."""

import ast
import inspect

from . import train_joint_b as joint


def main(argv=None):
    args = joint.parse_args(argv)
    if not args.val_policy_pt or not args.val_value_pt:
        raise ValueError("Experiment A requires the same external validation as B")

    # Use the live B implementation, refusing to run if its loss block changes.
    tree = ast.parse(inspect.getsource(joint.main))
    loss_block = ast.parse(
        "terms, weights = rank_terms(policy_diff(ix), pa, pb)\n"
        "(terms.sum() / weights.sum().clamp_min(1e-12)).backward()\n"
    ).body
    signatures = [ast.dump(node) for node in loss_block]
    removed = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            for i in range(len(node.body) - 1):
                if [ast.dump(s) for s in node.body[i:i + 2]] == signatures:
                    del node.body[i:i + 2]
                    removed += 1
                    break
    if removed != 1:
        raise RuntimeError("B policy training block changed; review A before running")

    metadata_updates = 0
    checkpoint_keys = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "meta.update":
            replacements = dict(policy_weight=0.0, policy_loss="disabled",
                                experiment="A", frozen_prefixes=list(joint.FROZEN) + ["policy_head."],
                                deployment_policy_ckpt=str(args.init_ckpt),
                                policy_metrics="diagnostic only; not the deployed R1 policy")
            node.keywords = [kw for kw in node.keywords if kw.arg not in replacements]
            node.keywords.extend(ast.keyword(arg=k, value=ast.parse(repr(v), mode="eval").body)
                                 for k, v in replacements.items())
            metadata_updates += 1
        if isinstance(node, ast.keyword) and node.arg == "joint_b_meta":
            node.arg = "value_a_meta"
            checkpoint_keys += 1
    if (metadata_updates, checkpoint_keys) != (1, 1):
        raise RuntimeError("B metadata layout changed; review A before running")

    original_scope = joint.set_scope

    def set_scope(model):
        original_scope(model)
        model.policy_head.requires_grad_(False)

    original_changes = joint.parameter_changes

    def parameter_changes(model, original):
        changes = original_changes(model, original)
        if changes["policy_head"]["changed"]:
            raise AssertionError("Frozen policy head changed")
        return changes

    namespace = dict(vars(joint), set_scope=set_scope, parameter_changes=parameter_changes)
    exec(compile(ast.fix_missing_locations(tree), joint.__file__, "exec"), namespace)
    return namespace["main"](argv)


if __name__ == "__main__":
    main()
