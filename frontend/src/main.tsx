import { createRoot } from 'react-dom/client';
import App from './App';

const appRoot = document.getElementById('root');
if (appRoot) {
  const root = createRoot(appRoot);
  root.render(<App />);
}
