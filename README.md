# DOCUMIND Quickstart

## Prerequisites

- [Ollama](https://ollama.com) installed and running (for LLM inference)
- [Git](https://git-scm.com) installed
- [Node.js](https://nodejs.org) (v18+) and [npm](https://www.npmjs.com) (v9+)
- [Python](https://python.org) (v3.9+) and [pip](https://pip.pypa.io) (v21+)

## Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/ishan15-jpg/documind.git
   cd documind
   ```

2. **Install dependencies**
   ```bash
   # Backend dependencies
   cd backend
   pip install fastapi uvicorn pydantic-settings

   # Frontend dependencies
   cd ../frontend
   npm install
   ```

3. **Set up environment variables**
   ```bash
   cp .env.example .env
   ```

4. **Start the application**
   ```bash
   # Start backend (port 8000)
   make dev

   # Start frontend (port 5173)
   cd frontend
   npm run dev
   ```

## Quickstart

To run the application:

1. Ensure Ollama is running with the required model (e.g., `ollama run llama3`)
2. Start the backend server on port 8000
3. Start the frontend dev server on port 5173
4. Open http://localhost:5173 in your browser

## Notes

- The backend API is available at http://localhost:8000
- Environment variables are loaded from `.env` (see `.env.example` for required fields)
- Development scripts are available in `Makefile`
- All files are tracked in git (no untracked files remain)