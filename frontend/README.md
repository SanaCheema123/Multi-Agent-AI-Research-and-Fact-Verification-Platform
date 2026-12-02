# Research Intelligence — standalone frontend prototype

This directory contains an independent React + Vite UI prototype for the FYP. It uses local illustrative data and browser state only. It does not import Python modules, call the research application, access an API, connect to a database, or call an LLM/model.

## Requirements

- Node.js 18 or newer
- npm

The website dependencies are declared in this directory's `package.json`; they are not added to the Python/backend requirements.

## Run locally

```powershell
cd frontend
npm install
npm run dev
```

Open the local Vite URL printed by the command. To create a static production build:

```powershell
npm run build
```

## Prototype behavior

- All charts, research records, evidence, claims, evaluation values, conflicts, and reports are illustrative sample data.
- New Research creates a simulated run in React state and advances only a frontend workflow display.
- Theme and display preferences are stored in browser `localStorage` only.
- Report downloads are generated in the browser and identify themselves as demonstration artifacts.
- No sample verdict, metric, source, or report represents a live execution or measured result.
