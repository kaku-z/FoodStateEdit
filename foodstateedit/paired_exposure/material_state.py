"""Describe the target material state for synthesis, without a removal command."""


def material_state_prompt(metadata):
    material = ', '.join(metadata['exposed_food'])
    dense = metadata['texture_pixels'] / max(metadata['domain_pixels'], 1) > .35
    layout = (f'A dense continuous bed of overlapping intact {material}, with complete coverage '
              'throughout the central food region. ' if dense else
              f'A natural group of intact {material}, nestled together with the nearby existing pieces. ')
    prompt = (layout + 'Real food photography. Complete natural silhouettes and continuous food surfaces, '
              'fine material texture, realistic thickness, natural contact shading and consistent lighting. '
              'Match the size, appearance and camera perspective of the surrounding food.')
    negative = ('perforated food, holes inside food, torn leaves, stencil cutouts, white patches inside food, '
                'flat pasted fragments, ghosting, smears, hand, person, utensil, text')
    return prompt, negative
