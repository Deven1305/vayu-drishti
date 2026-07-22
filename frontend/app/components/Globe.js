"use client";
import { useEffect, useRef } from "react";
import * as THREE from "three";

// Photoreal Three.js Earth for the landing page:
//   * NASA Blue-Marble texture + elevation bump map (CDN; MIT-licensed assets
//     bundled with the three-globe project)
//   * fresnel atmosphere shell (the thin blue rim real satellite shots have)
//   * star-field background, sun as a directional light
//   * pulsing hotspot markers on the most polluted Indian cities
//   * starts with INDIA facing the camera, then slow real-direction spin
// If the texture CDN is unreachable (offline demo), it falls back to the old
// stylised wireframe globe instead of showing a black ball.
const TEX = "https://unpkg.com/three-globe@2.31.0/example/img/";

// lat/lon -> position on a sphere of radius r (three.js Y-up frame)
function llToXYZ(lat, lon, r) {
  const phi = (90 - lat) * (Math.PI / 180);
  const theta = (lon + 180) * (Math.PI / 180);
  return new THREE.Vector3(
    -r * Math.sin(phi) * Math.cos(theta),
    r * Math.cos(phi),
    r * Math.sin(phi) * Math.sin(theta),
  );
}

// the hotspot pins (city, lat, lon, color by typical winter AQI band)
const HOTSPOTS = [
  ["Delhi", 28.61, 77.21, 0xef4444],
  ["Kolkata", 22.57, 88.36, 0xf97316],
  ["Mumbai", 19.08, 72.88, 0xeab308],
  ["Chennai", 13.08, 80.27, 0x84cc16],
  ["Lucknow", 26.85, 80.95, 0xf97316],
];

export default function Globe() {
  const mountRef = useRef(null);

  useEffect(() => {
    const mount = mountRef.current;
    const w = mount.clientWidth, h = mount.clientHeight;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, w / h, 0.1, 1000);
    camera.position.z = 6;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(w, h);
    mount.appendChild(renderer.domElement);

    // --- lighting: one "sun" + soft fill so the night side isn't pure black
    scene.add(new THREE.AmbientLight(0x8899bb, 0.55));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(-4, 1.5, 3);
    scene.add(sun);

    const globe = new THREE.Group();
    scene.add(globe);
    const R = 2;

    // rotate so the Indian subcontinent faces the camera on load
    // (llToXYZ puts lon 78°E at theta=258°; this Y-rotation brings it to +Z)
    globe.rotation.y = THREE.MathUtils.degToRad(258 - 90);

    // --- the Earth itself: photo texture, else wireframe fallback ----------
    const loader = new THREE.TextureLoader();
    loader.setCrossOrigin("anonymous");
    let earthMesh = null;

    const addFallbackGlobe = () => {
      const wire = new THREE.Mesh(
        new THREE.SphereGeometry(R, 48, 48),
        new THREE.MeshBasicMaterial({ color: 0x1e3a5f, wireframe: true, transparent: true, opacity: 0.35 }));
      const inner = new THREE.Mesh(
        new THREE.SphereGeometry(R * 0.98, 48, 48),
        new THREE.MeshBasicMaterial({ color: 0x0a1a33, transparent: true, opacity: 0.6 }));
      globe.add(inner); globe.add(wire);
    };

    loader.load(
      TEX + "earth-blue-marble.jpg",
      (map) => {
        map.colorSpace = THREE.SRGBColorSpace;
        const mat = new THREE.MeshPhongMaterial({
          map, shininess: 12, specular: new THREE.Color(0x223355),
        });
        // elevation bump map is a nice-to-have — attach if it arrives
        loader.load(TEX + "earth-topology.png", (bump) => {
          mat.bumpMap = bump; mat.bumpScale = 0.06; mat.needsUpdate = true;
        }, undefined, () => {});
        earthMesh = new THREE.Mesh(new THREE.SphereGeometry(R, 96, 96), mat);
        globe.add(earthMesh);
      },
      undefined,
      addFallbackGlobe,
    );

    // --- fresnel atmosphere rim (renders behind the sphere, additive) ------
    const atmosphere = new THREE.Mesh(
      new THREE.SphereGeometry(R * 1.06, 64, 64),
      new THREE.ShaderMaterial({
        vertexShader: `
          varying vec3 vNormal;
          void main() {
            vNormal = normalize(normalMatrix * normal);
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }`,
        fragmentShader: `
          varying vec3 vNormal;
          void main() {
            float glow = pow(0.72 - dot(vNormal, vec3(0.0, 0.0, 1.0)), 3.0);
            gl_FragColor = vec4(0.24, 0.55, 1.0, 1.0) * glow;
          }`,
        blending: THREE.AdditiveBlending,
        side: THREE.BackSide,
        transparent: true,
        depthWrite: false,
      }));
    scene.add(atmosphere);

    // --- star field ---------------------------------------------------------
    const starGeo = new THREE.BufferGeometry();
    const NS = 1600, spos = new Float32Array(NS * 3);
    for (let i = 0; i < NS; i++) {
      const r = 40 + Math.random() * 40;
      const phi = Math.acos(2 * Math.random() - 1), th = 2 * Math.PI * Math.random();
      spos[i * 3] = r * Math.sin(phi) * Math.cos(th);
      spos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(th);
      spos[i * 3 + 2] = r * Math.cos(phi);
    }
    starGeo.setAttribute("position", new THREE.BufferAttribute(spos, 3));
    scene.add(new THREE.Points(starGeo, new THREE.PointsMaterial({
      color: 0xd8e4ff, size: 0.09, transparent: true, opacity: 0.8, sizeAttenuation: true })));

    // --- pulsing pollution hotspots over Indian cities ----------------------
    const pins = [];
    HOTSPOTS.forEach(([, lat, lon, color]) => {
      const core = new THREE.Mesh(
        new THREE.SphereGeometry(0.028, 12, 12),
        new THREE.MeshBasicMaterial({ color }));
      core.position.copy(llToXYZ(lat, lon, R * 1.005));
      const halo = new THREE.Mesh(
        new THREE.SphereGeometry(0.055, 12, 12),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.35 }));
      halo.position.copy(core.position);
      globe.add(core); globe.add(halo);
      pins.push(halo);
    });

    // --- thin haze band (kept from the old design, subtler) -----------------
    const hazeGeo = new THREE.BufferGeometry();
    const M = 350, cpos = new Float32Array(M * 3), cols = new Float32Array(M * 3);
    const palette = [[0.9, 0.7, 0.05], [0.98, 0.45, 0.09], [0.94, 0.27, 0.27]];
    for (let i = 0; i < M; i++) {
      const r = 2.5 + Math.random() * 1.6, phi = Math.acos(2 * Math.random() - 1), th = 2 * Math.PI * Math.random();
      cpos[i * 3] = r * Math.sin(phi) * Math.cos(th);
      cpos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(th) * 0.6;   // flatten toward equator
      cpos[i * 3 + 2] = r * Math.cos(phi);
      const c = palette[Math.floor(Math.random() * palette.length)];
      cols[i * 3] = c[0]; cols[i * 3 + 1] = c[1]; cols[i * 3 + 2] = c[2];
    }
    hazeGeo.setAttribute("position", new THREE.BufferAttribute(cpos, 3));
    hazeGeo.setAttribute("color", new THREE.BufferAttribute(cols, 3));
    const haze = new THREE.Points(hazeGeo, new THREE.PointsMaterial({
      size: 0.04, vertexColors: true, transparent: true, opacity: 0.5 }));
    scene.add(haze);

    let raf, t = 0;
    const animate = () => {
      t += 0.016;
      globe.rotation.y += 0.0009;          // real direction (west→east), slow
      haze.rotation.y -= 0.0004;
      const pulse = 1 + 0.35 * Math.sin(t * 2.2);
      pins.forEach((p, i) => p.scale.setScalar(pulse + i * 0.03));
      renderer.render(scene, camera);
      raf = requestAnimationFrame(animate);
    };
    animate();

    const onResize = () => {
      const W = mount.clientWidth, H = mount.clientHeight;
      camera.aspect = W / H; camera.updateProjectionMatrix(); renderer.setSize(W, H);
    };
    window.addEventListener("resize", onResize);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", onResize);
      renderer.dispose();
      if (renderer.domElement.parentNode) mount.removeChild(renderer.domElement);
    };
  }, []);

  return <div ref={mountRef} className="landing-canvas" />;
}
