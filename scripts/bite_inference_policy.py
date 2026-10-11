"""Spend diffusion updates on uncertain food, reuse the fixed scene layers."""
def configure(policy,profile='balanced'):
    policy['inference_profile']=profile
    if profile=='full':
        policy['inference_steps']={stage:40 for stage in ['generate','detail','layers','exposure','harmonize']}
        policy['share_scene_appearance']=False
    elif profile=='balanced':
        # Strands retain the original detail budget until a separate texture
        # experiment supports reducing it. Other materials receive 32 steps.
        policy['inference_steps']=dict(generate=24,detail=40 if policy.get('material')=='strands' else 32,
                                       layers=20,exposure=28,harmonize=24)
        policy['share_scene_appearance']=True
        policy['scene_seed']=11
    else:raise ValueError('Unknown inference profile: '+profile)
    policy['version']='material-transfer-v7'
    return policy
