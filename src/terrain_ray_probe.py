"""Ray kernel for exact resource-layout admission; no policy or physics writes."""
import warp as wp

@wp.kernel
def cast(mesh_id: wp.uint64, points: wp.array(dtype=wp.vec3),
         distances: wp.array(dtype=float), normals: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    hit = wp.mesh_query_ray(mesh_id, points[i], wp.vec3(0., 0., -1.), 20.)
    distances[i] = -1.
    normals[i] = wp.vec3()
    if hit.result:
        distances[i] = hit.t
        normals[i] = hit.normal

