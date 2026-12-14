"""Projection applied between the policy backward pass and global norm clipping."""

import math

import torch


@torch.no_grad()
def project_gradients(proj_groups, e_map, method="lipg"):
    """Modify p.grad in place. e_map is keyed by id(p). Return mean cosine and removed energy fraction."""
    cos_list, pe_list = [], []
    for gname, gparams in proj_groups.items():
        dot_de, ne2, nd2 = 0.0, 0.0, 0.0
        for p in gparams:
            if p.grad is None:
                continue
            dg, eg = p.grad.detach(), e_map[id(p)]
            dot_de += torch.sum(dg.double() * eg.double()).item()
            ne2 += torch.sum(eg.double() * eg.double()).item()
            nd2 += torch.sum(dg.double() * dg.double()).item()
        if ne2 > 1e-12 and nd2 > 1e-12:
            c = dot_de / math.sqrt(nd2 * ne2)
            cos_list.append(c)
            do_proj = (dot_de > 0.0) if method == "lipg_1s" else True
            if do_proj:
                coeff = dot_de / (ne2 + 1e-12)
                pe_list.append(c * c)
                for p in gparams:
                    if p.grad is not None:
                        p.grad.add_(e_map[id(p)], alpha=-coeff)
    mean_cos_de = sum(cos_list) / max(len(cos_list), 1)
    mean_proj_energy = sum(pe_list) / max(len(pe_list), 1)
    return mean_cos_de, mean_proj_energy
