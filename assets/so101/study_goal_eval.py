def _strict(name, result):
    p = result["physics"]
    selected = p["selected"]
    if name in ("bowl_chip", "table_chip"):
        expected = (selected.startswith("chip_bond_") and
                    (selected == "chip_bond_trial") == (name == "table_chip"))
    else:
        expected = selected == name
    if not expected:
        raise ValueError("Scorer selected the wrong target")
    item = p["items"][selected]
    bad_lift = bool(p["wrong_lift"] or result.get("wrong_lift") or p["non_target_lifts"])
    broken = bool(p["broken_chips"] or result.get("broken_chips") or result.get("broken"))
    warning = bool(p["mujoco_warning"] or result.get("mujoco_warning"))
    grasp = bool(result["target_lifted"] and item["lifted"] and item["held_seconds"] >= .15
                 and not (bad_lift or broken or warning))
    return dict(strict_grasp=grasp, strict_placement=bool(grasp and p["strict_success"]),
                wrong_contact=bool(p["non_target_contacts"]), wrong_grasp=bad_lift,
                damage=broken, warning=warning)

def _totals(trials):
    return {k:sum(int(r[k]) for r in trials)
            for k in ("target_contact", "target_pinched", "target_lifted", "strict_grasp",
                      "success", "strict_placement", "wrong_contact", "wrong_grasp", "damage", "warning")}
