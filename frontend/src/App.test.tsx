import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import AppShell from "./App";

function renderApp() {
  const client = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
    },
  });
  return render(
    <QueryClientProvider client={client}>
      <AppShell />
    </QueryClientProvider>,
  );
}

describe("AppShell", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders the four navigation items and switches views honestly", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({
          status: "ok",
          service: "ai-performance-intelligence",
          version: "0.1.0",
          environment: "test",
          database_status: "ok",
          timestamp: "2026-01-01T00:00:00Z",
        }),
      }),
    );

    renderApp();

    expect(screen.getByRole("button", { name: "Overview" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Benchmarks" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Profiler" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Experiments" })).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText("0.1.0")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Benchmarks" }));
    expect(screen.getByRole("heading", { name: "Benchmarks" })).toBeInTheDocument();
    expect(screen.getByText("No benchmark trials available")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Profiler" }));
    expect(screen.getByRole("heading", { name: "Profiler" })).toBeInTheDocument();
    expect(screen.getByText("No profiler telemetry captured")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Experiments" }));
    expect(screen.getByRole("heading", { name: "Experiments" })).toBeInTheDocument();
    expect(screen.getByText("No experiment comparisons recorded")).toBeInTheDocument();
  });

  it("shows unreachable status when backend health request fails", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("offline")));

    renderApp();

    await waitFor(() => {
      expect(
        screen.getByText(/Backend API unreachable/i),
      ).toBeInTheDocument();
    });
  });
});
