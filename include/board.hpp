#pragma once

#include <array>
#include <cstddef>
#include <string>

#include "bitboard.hpp"
#include "types.hpp"
#include "move.hpp"
#include "zobrist.hpp"


inline constexpr const char* STARTING_FEN =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

class Board {
   public:
    Board();

    void setStartingPosition();

    // Strictly validates 'fen' (the two counters may be omitted). Never throws on
    // malformed input: returns false and leaves the board unchanged.
    // Castling rights without the matching king and rook are dropped.
    bool setFen(const std::string& fen);
    std::string toFen() const;

    Bitboard pieces(Colour c) const { return colours_[static_cast<int>(c)]; }
    Bitboard pieces(PieceType pt) const {
        if (pt == PieceType::NONE) return 0ULL;
        return pieces(Colour::WHITE, pt) | pieces(Colour::BLACK, pt);
    }
    Bitboard pieces(Colour c, PieceType pt) const {
        if (c == Colour::NONE || pt == PieceType::NONE) return 0ULL;
        return pieces_[static_cast<size_t>(makePiece(c, pt))];
    }
    Bitboard occupied() const { return colours_[0] | colours_[1]; }
    Bitboard empty() const { return ~occupied(); }

    Piece pieceAt(Square s) const { return mailbox_[static_cast<size_t>(s)]; }
    Colour sideToMove() const { return sideToMove_; }
    CastlingRights castlingRights() const { return castling_; }
    Square enPassantSquare() const { return epSquare_; }
    int halfmoveClock() const { return halfmoveClock_; }
    int fullmoveNumber() const { return fullmoveNumber_; }
    // Zobrist key, kept up to date by every change (equals Zobrist::computeHash;
    // putPiece and removePiece leave out the en passant part, which hangs on the pawns)
    Key key() const { return key_; }
    // The en passant part of the key: zero unless a pawn can take on the square
    // (pins aside), so that a position equals its later recurrence
    Key enPassantKey() const;

    // True if no sequence of legal moves can end in mate: bare kings, one minor piece,
    // or bishops only, all on one square colour
    bool isDeadPosition() const;

    void putPiece(Piece p, Square s);
    void removePiece(Square s);
    void makeMove(Move m);
    void flipSideToMove();  // For null move pruning: passes the turn

    
   private:
    std::array<Bitboard, 12> pieces_{};  // Bitboard for each of the 12 piece types
    std::array<Bitboard, 2> colours_{};  // Bitboard for White (0) and Black (1)
    std::array<Piece, 64> mailbox_{};    // Quick square-to-piece lookup array

    Colour sideToMove_{Colour::WHITE};
    CastlingRights castling_{CastlingRights::NONE};
    Square epSquare_{Square::SQ_NONE};
    int halfmoveClock_{0};
    int fullmoveNumber_{1};
    Key key_{0};

    void clear();
    bool parseFen(const std::string& fen);
    bool parsePlacement(const std::string& placement);
    bool parseCastling(const std::string& castling);
    bool parseEnPassant(const std::string& ep);
};
