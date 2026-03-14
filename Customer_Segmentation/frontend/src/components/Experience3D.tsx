import React, { useEffect, useRef } from 'react';

interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  radius: number;
  color: string;
  alpha: number;
  pulseSpeed: number;
  pulsePhase: number;
}

const COLORS = ['#3b82f6', '#8b5cf6', '#0ea5e9', '#d946ef', '#6366f1'];

function randomBetween(a: number, b: number) {
  return a + Math.random() * (b - a);
}

export default function Experience3D() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animFrameRef = useRef<number>(0);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let width = window.innerWidth;
    let height = window.innerHeight;
    canvas.width = width;
    canvas.height = height;

    const PARTICLE_COUNT = Math.min(Math.floor((width * height) / 14000), 100);
    const MAX_DIST = 160;

    const particles: Particle[] = Array.from({ length: PARTICLE_COUNT }, () => ({
      x: randomBetween(0, width),
      y: randomBetween(0, height),
      vx: randomBetween(-0.35, 0.35),
      vy: randomBetween(-0.35, 0.35),
      radius: randomBetween(1.5, 3.5),
      color: COLORS[Math.floor(Math.random() * COLORS.length)],
      alpha: randomBetween(0.4, 0.9),
      pulseSpeed: randomBetween(0.015, 0.04),
      pulsePhase: randomBetween(0, Math.PI * 2),
    }));

    let tick = 0;

    const draw = () => {
      tick++;
      ctx.clearRect(0, 0, width, height);

      // deep background gradient
      const bgGrad = ctx.createRadialGradient(
        width * 0.2, height * 0.3, 0, width * 0.5, height * 0.5, Math.max(width, height)
      );
      bgGrad.addColorStop(0, 'rgba(10, 18, 42, 1)');
      bgGrad.addColorStop(0.5, 'rgba(6, 10, 28, 1)');
      bgGrad.addColorStop(1, 'rgba(2, 6, 23, 1)');
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, width, height);

      // subtle diagonal grid lines
      ctx.strokeStyle = 'rgba(59, 130, 246, 0.035)';
      ctx.lineWidth = 1;
      const gridSpacing = 60;
      for (let x = -height; x < width + height; x += gridSpacing) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x + height, height);
        ctx.stroke();
      }
      for (let x = width + height; x > -height; x -= gridSpacing) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x - height, height);
        ctx.stroke();
      }

      // move particles
      for (const p of particles) {
        p.x += p.vx;
        p.y += p.vy;
        if (p.x < 0) p.x = width;
        if (p.x > width) p.x = 0;
        if (p.y < 0) p.y = height;
        if (p.y > height) p.y = 0;
      }

      // draw edges
      for (let i = 0; i < particles.length; i++) {
        for (let j = i + 1; j < particles.length; j++) {
          const pa = particles[i];
          const pb = particles[j];
          const dx = pa.x - pb.x;
          const dy = pa.y - pb.y;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist < MAX_DIST) {
            const opacity = (1 - dist / MAX_DIST) * 0.3;
            ctx.beginPath();
            const grad = ctx.createLinearGradient(pa.x, pa.y, pb.x, pb.y);
            grad.addColorStop(0, pa.color.replace(')', `, ${opacity})`).replace('rgb', 'rgba'));
            grad.addColorStop(1, pb.color.replace(')', `, ${opacity})`).replace('rgb', 'rgba'));
            ctx.strokeStyle = grad;
            ctx.lineWidth = (1 - dist / MAX_DIST) * 1.2;
            ctx.moveTo(pa.x, pa.y);
            ctx.lineTo(pb.x, pb.y);
            ctx.stroke();
          }
        }
      }

      // draw nodes
      for (const p of particles) {
        const pulse = Math.sin(tick * p.pulseSpeed + p.pulsePhase);
        const r = p.radius + pulse * 0.8;
        const alpha = p.alpha + pulse * 0.15;

        // glow
        const glow = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, r * 5);
        glow.addColorStop(0, p.color.replace('rgb(', 'rgba(').replace(')', `, ${alpha * 0.35})`));
        glow.addColorStop(1, 'transparent');
        ctx.beginPath();
        ctx.arc(p.x, p.y, r * 5, 0, Math.PI * 2);
        ctx.fillStyle = glow;
        ctx.fill();

        // core dot
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
        ctx.fillStyle = p.color.replace('rgb(', 'rgba(').replace(')', `, ${alpha})`);
        ctx.fill();
      }

      animFrameRef.current = requestAnimationFrame(draw);
    };

    draw();

    const handleResize = () => {
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = width;
      canvas.height = height;
    };
    window.addEventListener('resize', handleResize);

    return () => {
      cancelAnimationFrame(animFrameRef.current);
      window.removeEventListener('resize', handleResize);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      style={{
        position: 'fixed',
        top: 0,
        left: 0,
        width: '100%',
        height: '100%',
        zIndex: -1,
        pointerEvents: 'none',
        display: 'block',
      }}
    />
  );
}
