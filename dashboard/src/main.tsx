import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { createBrowserRouter, Navigate, RouterProvider } from "react-router-dom";
import { Layout } from "./components/Layout";
import { DecidePage } from "./pages/Decide";
import { PolicyPage } from "./pages/Policy";
import { ReplayPage } from "./pages/Replay";
import { ScenarioPage } from "./pages/Scenario";
import { ResultsPage } from "./pages/Results";
import "./styles.css";

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } },
});

const router = createBrowserRouter([
  {
    element: <Layout />,
    children: [
      { path: "/", element: <Navigate to="/results" replace /> },
      { path: "/results", element: <ResultsPage /> },
      { path: "/policy", element: <PolicyPage /> },
      { path: "/decide", element: <DecidePage /> },
      { path: "/replay", element: <ReplayPage /> },
      { path: "/scenario", element: <ScenarioPage /> },
      { path: "*", element: <Navigate to="/results" replace /> },
    ],
  },
]);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </StrictMode>,
);
