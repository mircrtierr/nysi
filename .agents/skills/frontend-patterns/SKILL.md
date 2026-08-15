---
name: frontend-patterns
description: HTML5, CSS3, Vanilla JavaScript, GSAP animations, and Three.js WebGL rendering guidelines.
origin: ECC
---

# SmartAttend Frontend Development Patterns

Guidelines for creating beautiful, accessible, and responsive user interfaces using Vanilla HTML, CSS, JavaScript, GSAP, and Three.js.

---

## 🎨 Design System & CSS Variables

Ensure all UI components utilize the semantic layout theme tokens defined in `layout.html`:
```css
:root[data-theme="light"] {
    --bg: #f5f5f7;
    --card-bg: #ffffff;
    --text: #0a0a0a;
    --border: #e4e4e7;
    --shadow: 0 1px 3px rgba(0,0,0,0.04);
}

:root[data-theme="dark"] {
    --bg: #09090b;
    --card-bg: #18181b;
    --text: #fafafa;
    --border: #27272a;
}
```

---

## ⚙️ GSAP Animation Guidelines

### 1. Snappy Entrances
Keep transition load staggers fast and professional. Use a duration of `0.4s` to `0.5s` and clean eases:
```javascript
gsap.from('.card', {
    opacity: 0,
    y: 15,
    duration: 0.45,
    stagger: 0.03,
    ease: 'power3.out',
    clearProps: 'all' // Reset inline styles after completion
});
```

### 2. Welcome Screen Transition Loader
Show a biometric welcome screen overlay (`#dashboard-welcome-loader`) on the user's first entry to the dashboard, and animate it sliding out of view to reveal the workspace cards:
```javascript
gsap.to('#dashboard-welcome-loader', {
    yPercent: -100,
    duration: 0.85,
    ease: 'power4.inOut',
    delay: 1.6,
    onComplete: () => {
        document.getElementById('dashboard-welcome-loader').style.display = 'none';
    }
});
```

---

## 🌐 Three.js WebGL Rendering

### 1. Alpha Renderer & Antialiasing
Always configure the renderer to support alpha transparency (to overlay on background colors) and antialiasing:
```javascript
const renderer = new THREE.WebGLRenderer({ canvas: canvas, alpha: true, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
```

### 2. Container Resize Bounds
Ensure that WebGL viewport bounds scale exactly to their parent container dimensions instead of the global window:
```javascript
window.addEventListener('resize', () => {
    camera.aspect = parent.clientWidth / parent.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(parent.clientWidth, parent.clientHeight);
});
```

---

## 🌎 Roster & Input Forms

### 1. Access Control Fields
Provide user feedback by lighting input fields on selection or autocomplete:
```javascript
input.addEventListener('focus', () => {
    input.style.borderColor = 'var(--primary)';
    input.style.boxShadow = '0 0 0 3px var(--glow)';
});
```

### 2. Language Translation Interception
Support language translations dynamically by updating attributes:
```javascript
document.querySelectorAll('[data-i18n]').forEach(el => {
    const key = el.getAttribute('data-i18n');
    el.innerText = translateText(key, el.innerText);
});
```
