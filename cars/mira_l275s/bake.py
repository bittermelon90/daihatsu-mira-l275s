"""bake.py : soft light worked out by Blender and kept in baked/ : paint_ao.png (outside, left half: how much sky each place sees) and cabin_light.npz (common picture of the cabin: sky light that comes in through the windows with its reflections, and the narrow corners).
Run by build.py --bake ; without Blender the kept files are used."""
import sys, os, json, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); TMP = HERE + '/build/_tmp'


def blender():
    import bpy, numpy as np
    Z = np.load(TMP + '/bake.npz'); J = json.load(open(TMP + '/bake.json')); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.render.engine = 'CYCLES'; pr = bpy.context.preferences.addons['cycles'].preferences
    try:
        pr.compute_device_type = 'OPTIX'; pr.get_devices(); [setattr(d, 'use', True) for d in pr.devices]; sc.cycles.device = 'GPU'
    except Exception as e: print('CPU', e)
    w = bpy.data.worlds.new('w'); sc.world = w; X = lambda p: np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1); O = {}
    def mesh(name):
        V, N, U, T = [Z[name + k] for k in ('_V', '_N', '_U', '_T')]; me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co', X(V).ravel()); me.loops.add(len(T) * 3); me.loops.foreach_set('vertex_index', T.ravel()); me.polygons.add(len(T)); me.polygons.foreach_set('loop_start', np.arange(len(T)) * 3); me.polygons.foreach_set('loop_total', np.full(len(T), 3)); me.update(calc_edges=True); uv = me.uv_layers.new(name='u'); q = U[T.ravel()].copy(); q[:, 1] = 1 - q[:, 1]; uv.data.foreach_set('uv', q.ravel()); me.normals_split_custom_set_from_vertices(X(N).tolist()); ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob); O[name] = ob; return ob
    for n in J['all']: mesh(n)
    bpy.ops.mesh.primitive_plane_add(size=300); g = bpy.context.object
    def only(ob, hide=()):
        for o in list(O.values()) + [g]: o.hide_render = o.name in hide or (o is g and 'ground' in hide); o.select_set(False)
        ob.hide_render = False; ob.select_set(True); bpy.context.view_layer.objects.active = ob
    def material(ob, base=None, colour=.12):
        m = bpy.data.materials.new(ob.name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); b = nt.nodes.new('ShaderNodeBsdfDiffuse'); e = nt.nodes.new('ShaderNodeOutputMaterial'); nt.links.new(b.outputs[0], e.inputs[0]); b.inputs[0].default_value = (colour, colour, colour, 1)
        if base is not None: q = nt.nodes.new('ShaderNodeTexImage'); q.image = base; nt.links.new(q.outputs[0], b.inputs[0])
        ob.data.materials.clear(); ob.data.materials.append(m); return nt
    material(g); n = J['size']; base = bpy.data.images.load(TMP + '/cab_colour.png'); w.use_nodes = True; bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = 1.; cab = [k for k in O if k.startswith('cab_')]; sc.cycles.max_bounces = 6; sc.cycles.diffuse_bounces = 6; T = {}
    for k in O:
        if k != 'half' and not k.startswith('cab_'): material(O[k], None, .25)
    for k in cab: T[k] = material(O[k], base)
    out = {}
    for key, kind, smp in (('light', 'DIFFUSE', J['samples']), ('near', 'AO', 128)):
        im = bpy.data.images.new(key, n, n, float_buffer=True, is_data=True); sc.render.bake.target = 'IMAGE_TEXTURES'; sc.render.bake.margin = 3; sc.render.bake.margin_type = 'EXTEND'; w.light_settings.distance = .11; sc.cycles.samples = smp
        for i, k in enumerate(cab):
            t = T[k].nodes.new('ShaderNodeTexImage'); t.image = im; T[k].nodes.active = t; only(O[k], ['half'] + [c for c in cab if c != 'cab_body' and c != k] * (k == 'cab_body')); a = dict(pass_filter={'DIRECT', 'INDIRECT'}) if kind == 'DIFFUSE' else {}; bpy.ops.object.bake(type=kind, use_clear=i == 0, **a)
        q = np.empty(n * n * 4, 'f'); im.pixels.foreach_get(q); out[key] = np.float16(q.reshape(n, n, 4)[::-1, :, :3].mean(2))
    np.savez(TMP + '/bake_out.npz', **out)
    ob = O['half']; m = bpy.data.materials.new('p'); m.use_nodes = True; im = bpy.data.images.new('ao', 1024, 1024, float_buffer=False); t = m.node_tree.nodes.new('ShaderNodeTexImage'); t.image = im; m.node_tree.nodes.active = t; ob.data.materials.clear(); ob.data.materials.append(m); only(ob, J['hide'].get('half', [])); sc.render.bake.target = 'IMAGE_TEXTURES'; sc.render.bake.margin = 10; w.light_settings.distance = 1.2; sc.cycles.samples = 256; bpy.ops.object.bake(type='AO'); im.filepath_raw = TMP + '/paint_ao.png'; im.file_format = 'PNG'; im.save()


def run(o, P, colour, wheels_world, size=2048, samples=768):
    """o: outside parts, P: parts of the cabin with their places in the common picture (uv), colour: that picture without light, wheels_world: tyres and rims at their places"""
    import numpy as np, shutil, cv2
    os.makedirs(TMP, exist_ok=True); A = {}; al = []
    def put(n, L):
        k, V, N, U, T = 0, [], [], [], []
        for v, nn, u, t in L: V.append(v); N.append(nn); U.append(u if u is not None else v[:, :2] * 0); T.append(np.asarray(t) + k); k += len(v)
        A.update({n + '_V': np.concatenate(V), n + '_N': np.concatenate(N), n + '_U': np.concatenate(U), n + '_T': np.concatenate(T).astype(np.int32)}); al.append(n)
    for k in o:
        if k not in ('glass', 'glass_front', 'glass_rear', 'lens', 'visor'): put('x_' + k, o[k])
    for g in sorted({p['g'] for p in P}, key=lambda q: q != 'body'): put('cab_' + g, [(p['v'], p['n'], p['uv'], p['t']) for p in P if p['g'] == g])
    for k, L in wheels_world.items(): put('t_' + k, L)
    put('half', [o.half]); cv2.imwrite(TMP + '/cab_colour.png', cv2.resize(np.uint8(np.clip(colour, 0, 255))[:, :, ::-1], (1024, 1024), interpolation=cv2.INTER_AREA)); np.savez(TMP + '/bake.npz', **A); json.dump(dict(all=al, hide=dict(half=['ground']), size=size, samples=samples), open(TMP + '/bake.json', 'w')); r = subprocess.run([os.environ.get('BLENDER', 'blender'), '-b', '--factory-startup', '-P', os.path.abspath(__file__)], capture_output=True, text=True, encoding='utf-8', errors='replace')
    if not os.path.exists(TMP + '/bake_out.npz') or not os.path.exists(TMP + '/paint_ao.png'): print(r.stdout[-1500:], r.stderr[-2500:]); raise SystemExit('bake failed')
    with np.load(TMP + '/bake_out.npz') as q: B = {k: q[k].astype(np.float32) for k in q.files}
    os.makedirs(HERE + '/baked', exist_ok=True); np.savez_compressed(HERE + '/baked/cabin_light.npz', light=np.uint16(np.clip(B['light'], 0, 1.3) * 50000), near=np.uint8(np.clip(B['near'], 0, 1) * 255 + .5)); shutil.move(TMP + '/paint_ao.png', HERE + '/baked/paint_ao.png'); os.remove(TMP + '/bake_out.npz'); print('baked: light', np.percentile(B['light'], [1, 10, 50, 90, 99]).round(3), 'near', np.percentile(B['near'], [1, 10, 50, 90]).round(2))


if 'bpy' in sys.modules or '--factory-startup' in sys.argv: blender()
