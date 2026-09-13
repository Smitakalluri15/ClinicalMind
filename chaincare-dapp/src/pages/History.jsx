import React from 'react';
import { useWallet } from '../hooks/useWallet';

export default function History() {
  const { isConnected, account } = useWallet();

  const mockHistory = [
    {
      id: "1",
      ngo: "Green Canopy Reforest",
      amount: "0.0800 ETH",
      date: "Jun 28, 2026",
      txHash: "0xa81c...99a0",
      gasStatus: "Sponsored",
    },
    {
      id: "2",
      ngo: "Clean Water Horizons",
      amount: "0.2500 ETH",
      date: "Jun 21, 2026",
      txHash: "0xb102...3d4f",
      gasStatus: "Sponsored",
    },
    {
      id: "3",
      ngo: "Code for Tomorrow",
      amount: "0.0500 ETH",
      date: "Jun 14, 2026",
      txHash: "0xc883...e1a2",
      gasStatus: "Sponsored",
    },
  ];

  return (
    <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8 bg-slate-950 text-slate-100 min-h-screen">
      <div className="max-w-3xl mb-12">
        <h1 className="text-3xl font-extrabold tracking-tight sm:text-4xl text-white">
          Donation History
        </h1>
        <p className="mt-3 text-lg text-slate-400">
          Review all your contributions to NGOs on Base Sepolia. Every transaction listed below has had its gas fees fully sponsored by ChainCare.
        </p>
      </div>

      {!isConnected ? (
        <div className="rounded-2xl border border-slate-900 bg-slate-900/10 p-12 text-center max-w-2xl mx-auto">
          <svg className="mx-auto h-12 w-12 text-slate-600" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.5">
            <path strokeLinecap="round" strokeLinejoin="round" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
          </svg>
          <h3 className="mt-4 text-lg font-semibold text-white">No Wallet Connected</h3>
          <p className="mt-2 text-sm text-slate-400">
            Please connect your MetaMask wallet to retrieve and display your personal donation history.
          </p>
        </div>
      ) : (
        <div className="overflow-hidden rounded-2xl border border-slate-900 bg-slate-900/20 backdrop-blur-sm">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-900 bg-slate-950 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  <th className="px-6 py-4">NGO Recipient</th>
                  <th className="px-6 py-4">Amount</th>
                  <th className="px-6 py-4">Date</th>
                  <th className="px-6 py-4">Transaction Hash</th>
                  <th className="px-6 py-4">Gas Fee</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-900 text-sm">
                {mockHistory.map((tx) => (
                  <tr key={tx.id} className="hover:bg-slate-900/30 transition-colors">
                    <td className="px-6 py-4 font-semibold text-white">{tx.ngo}</td>
                    <td className="px-6 py-4 text-indigo-300 font-mono font-semibold">{tx.amount}</td>
                    <td className="px-6 py-4 text-slate-400">{tx.date}</td>
                    <td className="px-6 py-4">
                      <a
                        href={`https://sepolia.basescan.org/tx/${tx.txHash}`}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-indigo-400 hover:text-indigo-300 font-mono flex items-center space-x-1"
                      >
                        <span>{tx.txHash}</span>
                        <svg className="h-3 w-3 inline" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
                          <path strokeLinecap="round" strokeLinejoin="round" d="M10 6H6a2 2 0 00-2 2v10a2 2 0 002 2h10a2 2 0 002-2v-4M14 4h6m0 0v6m0-6L10 14" />
                        </svg>
                      </a>
                    </td>
                    <td className="px-6 py-4">
                      <span className="inline-flex items-center rounded-full bg-emerald-950/50 border border-emerald-900/30 px-2.5 py-0.5 text-xs font-semibold text-emerald-400">
                        {tx.gasStatus}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
