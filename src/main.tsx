import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import './shared/aquarius.css';
import './ui/styles.css';
// Obsidian design layer must load after the legacy sheet so its overrides win
import './ui/obsidian.css';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
